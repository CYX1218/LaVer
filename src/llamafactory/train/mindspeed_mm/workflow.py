"""Adapt the LaVer SFT workflow to the native MindSpeed-MM Trainer."""

import gc
import os
import random
from math import ceil, nextafter
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
from transformers import HfArgumentParser, Seq2SeqTrainingArguments

from ...data import (
    SFTDataCollatorWith4DAttentionMask,
    SFTDataCollatorWith4DAttentionMaskBidirection,
    get_dataset,
    get_template_and_fix_tokenizer,
)
from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ...hparams import DataArguments, FinetuningArguments, ModelArguments
from ...model import load_model, load_tokenizer
from ...model.llava.modeling_llava import LlavaForConditionalGeneration
from .dataloader import build_sft_dataloader
from .model_fsdp import keep_image_mask, shard_laver_model
from .stage2 import attach_stage2_schedule, prepare_stage2, restore_stage2_state, stage2_state


logger = get_logger(__name__)


def run_sft(config: dict[str, Any]) -> None:
    os.environ["NON_MEGATRON"] = "true"
    from mindspeed_mm.fsdp.checkpoint.dcp_checkpointer import DistributedCheckpointer
    from mindspeed_mm.fsdp.params.argument import Arguments
    from mindspeed_mm.fsdp.train.trainer import Trainer
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    config = config.copy()
    native_config = config.pop("mindspeed_mm", {})
    output_dir = Path(config.pop("output_dir")).absolute()
    bf16 = config.pop("bf16", False)
    if not config.pop("do_train", True) or config.pop("optim", "adamw_torch") != "adamw_torch":
        raise ValueError("The MindSpeed-MM SFT entry expects do_train and optim=adamw_torch.")

    # These options belong to the Hugging Face launcher and Trainer.
    for key in ("deepspeed", "accelerator_config", "ddp_timeout", "logging_nan_inf_filter", "report_to"):
        config.pop(key, None)

    if not config.pop("overwrite_output_dir", False) and output_dir.is_dir() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}. Set overwrite_output_dir or choose a new one.")

    steps = config.pop("max_steps", -1)
    if steps <= 0:
        raise ValueError("Set max_steps to a positive value for MindSpeed-MM training.")
    warmup_ratio = config.pop("warmup_ratio", 0.0)
    warmup_steps = config.pop("warmup_steps", 0) or ceil(steps * warmup_ratio)
    warmup_ratio = warmup_steps / steps
    if int(warmup_ratio * steps) < warmup_steps:
        warmup_ratio = nextafter(warmup_ratio, 1.0)

    save_strategy = config.pop("save_strategy", "steps")
    eval_strategy = config.pop("eval_strategy", "no")
    if save_strategy not in ("steps", "no") or eval_strategy not in ("steps", "no"):
        raise ValueError("MindSpeed-MM supports step-based saving and evaluation, or strategy=no.")
    save_steps = config.pop("save_steps", 500)
    eval_steps = config.pop("eval_steps", None)
    log_steps = config.pop("logging_steps", 500)
    eval_batch_size = config.pop("per_device_eval_batch_size", 8)
    drop_last = config.pop("dataloader_drop_last", False)
    loader_options = {
        "num_workers": config.pop("dataloader_num_workers", 0),
        "pin_memory": config.pop("dataloader_pin_memory", True),
        "prefetch_factor": config.pop("dataloader_prefetch_factor", None),
    }
    training = {
        "train_iters": steps,
        "micro_batch_size": config.pop("per_device_train_batch_size", 8),
        "gradient_accumulation_steps": config.pop("gradient_accumulation_steps", 1),
        "seed": config.pop("seed", 42),
        "optimizer": "adamw",
        "lr": config.pop("learning_rate", 5e-5),
        "lr_decay_style": config.pop("lr_scheduler_type", "linear"),
        "lr_warmup_ratio": warmup_ratio,
        "weight_decay": config.pop("weight_decay", 0.0),
        "adam_beta1": config.pop("adam_beta1", 0.9),
        "adam_beta2": config.pop("adam_beta2", 0.999),
        "adam_eps": config.pop("adam_epsilon", 1e-8),
        "clip_grad": config.pop("max_grad_norm", 1.0),
        "log_interval": log_steps,
        "save_interval": save_steps if save_strategy == "steps" else 0,
        "val_interval": (eval_steps or log_steps) if eval_strategy == "steps" else 0,
        "save": str(output_dir / "checkpoint"),
    }
    native_training = native_config.get("training", {})
    common_keys = training.keys() & native_training.keys()
    if common_keys:
        raise ValueError(f"Set these options through the common training arguments: {', '.join(sorted(common_keys))}.")
    native_data = native_config.get("data", {})
    native_loader = {
        "dataloader_mode": "map",
        "sampler_type": "BaseSequentialSampler",
        "shuffle": False,
        **native_data.get("dataloader_param", {}),
        "drop_last": drop_last,
        "pin_memory": loader_options["pin_memory"],
        "num_workers": loader_options["num_workers"],
    }
    native_args = Arguments(
        **{
            **native_config,
            "data": {**native_data, "dataloader_param": native_loader},
            "training": {**native_training, **training},
        }
    )
    if native_args.training.train_epochs is not None:
        raise ValueError("Set max_steps for MindSpeed-MM instead of mindspeed_mm.training.train_epochs.")

    model_args, data_args, finetuning_args = HfArgumentParser(
        (ModelArguments, DataArguments, FinetuningArguments)
    ).parse_dict(config)
    if finetuning_args.stage != "sft" or finetuning_args.finetuning_type != "full":
        raise ValueError("The MindSpeed-MM CLI currently supports full SFT.")
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size > 1 and native_args.parallel.fully_shard_parallel_size != world_size:
        raise ValueError("Multi-NPU SFT requires one FSDP2 group over all ranks.")
    if model_args.use_laver and (world_size < 2 or native_args.features.loss_cfg.loss_type != "raw"):
        raise ValueError("Stage2 requires multi-NPU FSDP2 and mindspeed_mm.features.loss_cfg.loss_type=raw.")
    if data_args.streaming and native_args.data.dataloader_param.enable_preload:
        raise ValueError("Set mindspeed_mm.data.dataloader_param.enable_preload=false for stateful streaming.")

    model_args.device_map = {"": "cpu"}
    model_args.compute_dtype = torch.bfloat16 if bf16 else torch.float32
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    model = None
    teacher_callback = None

    def model_provider():
        nonlocal model, teacher_callback
        model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True)
        if model_args.use_laver:
            teacher_callback = prepare_stage2(model, model_args, finetuning_args, native_args.training)
        elif world_size > 1 and isinstance(model, LlavaForConditionalGeneration) and not finetuning_args.freeze_language_model:
            model.fully_shard = MethodType(shard_laver_model, model)
            backbone = model.language_model
            if (
                model_args.image_full_attn
                and backbone.config._attn_implementation == "sdpa"
                and hasattr(backbone, "_update_causal_mask_image_full_attn")
            ):
                keep_image_mask(backbone)
        if bf16:
            model.forward = torch.autocast("npu", dtype=torch.bfloat16)(model.forward)
        return model

    def dataloader_provider(args):
        data_training_args = Seq2SeqTrainingArguments(output_dir=str(output_dir), use_cpu=True)
        if data_args.streaming:
            # The shared loader uses this value as the local file's logical shard count.
            data_training_args.dataloader_num_workers = world_size * max(1, loader_options["num_workers"])
            data_training_args.seed = args.training.seed
        dataset = get_dataset(template, model_args, data_args, data_training_args, stage="sft", **tokenizer_module)
        collator_class = (
            SFTDataCollatorWith4DAttentionMaskBidirection if model_args.image_full_attn else SFTDataCollatorWith4DAttentionMask
        )
        collator = collator_class(
            template=template,
            model=model,
            pad_to_multiple_of=8,
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=model.config._attn_implementation,
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        train_loader = build_sft_dataloader(
            dataset["train_dataset"],
            batch_size=args.training.micro_batch_size,
            collator=collator,
            seed=args.training.seed,
            shuffle=args.data.dataloader_param.shuffle,
            drop_last=drop_last,
            loader_options=loader_options,
        )
        if not data_args.streaming and len(train_loader) == 0:
            raise ValueError("The training dataset has no batches with the current batch size and drop_last setting.")

        val_dataset = dataset.get("eval_dataset")
        if native_args.training.val_interval and val_dataset is not None:
            if data_args.streaming:
                val_loader = build_sft_dataloader(
                    val_dataset, batch_size=eval_batch_size, collator=collator, seed=args.training.seed,
                    shuffle=False, drop_last=False, loader_options=loader_options,
                )
            else:
                val_sampler = StatefulDistributedSampler(val_dataset, shuffle=False) if world_size > 1 else None
                val_loader = StatefulDataLoader(
                    val_dataset, batch_size=eval_batch_size, collate_fn=collator, sampler=val_sampler, **loader_options
                )
            return train_loader, val_loader
        return train_loader

    class NpuCheckpointer(DistributedCheckpointer):
        stage2_group = None

        @classmethod
        def _get_stage2_group(cls):
            if cls.stage2_group is None:
                # The default HCCL group is bound to an NPU device; new_group would
                # inherit that device id and look up a Gloo backend for NPU, which
                # fails. Temporarily hide the binding while creating the CPU group.
                default_group = torch.distributed.distributed_c10d._get_default_group()
                bound_device = default_group.bound_device_id
                default_group.bound_device_id = None
                try:
                    cls.stage2_group = torch.distributed.new_group(backend="gloo")
                finally:
                    default_group.bound_device_id = bound_device
            return cls.stage2_group

        @classmethod
        def execute_save(cls, save_state, storage_writer, save_async):
            if teacher_callback is None or save_async:
                return super().execute_save(save_state, storage_writer, save_async)

            from torch.distributed.checkpoint import save

            # Stage2's DCP planner exchanges large Python metadata through the CPU group.
            save(save_state, storage_writer=storage_writer, process_group=cls._get_stage2_group())
            gc.collect()
            torch.npu.empty_cache()
            torch.npu.synchronize()

        @classmethod
        def load(cls, path, state, process_group=None, **kwargs):
            if teacher_callback is not None and process_group is None:
                process_group = cls._get_stage2_group()
            return super().load(path, state, process_group=process_group, **kwargs)

        @classmethod
        def _save_extra_state(cls, checkpoint_dir, state):
            extra = state.get("extra_state", {})
            if teacher_callback is not None:
                extra["stage2_state"] = stage2_state(teacher_callback)
            if "torch_rng_state" in extra:
                extra["npu_rng_state"] = torch.npu.get_rng_state()
                if teacher_callback is not None:
                    extra["python_rng_state"] = random.getstate()
                    extra["numpy_rng_state"] = np.random.get_state()
            super()._save_extra_state(checkpoint_dir, state)

        @classmethod
        def _load_extra_state(cls, checkpoint_dir, state):
            super()._load_extra_state(checkpoint_dir, state)
            extra = state.get("extra_state", {})
            if teacher_callback is not None:
                if "stage2_state" not in extra:
                    raise ValueError("Stage2 resume requires the saved LaVer training schedule.")
                restore_stage2_state(teacher_callback, extra["stage2_state"])
            if not native_args.training.no_load_rng:
                rng_state = extra.get("npu_rng_state")
                if rng_state is not None:
                    torch.npu.set_rng_state(rng_state)
                else:
                    logger.warning_rank0("The checkpoint has no NPU RNG state to restore.")
                if teacher_callback is not None and "torch_rng_state" in extra:
                    random.setstate(extra["python_rng_state"])
                    np.random.set_state(extra["numpy_rng_state"])

    class NpuTrainer(Trainer):
        def get_checkpointer(self):
            return NpuCheckpointer

    logger.info_rank0(f"Training LaVer SFT with MindSpeed-MM. Checkpoints will be saved in {native_args.training.save}.")
    hooks = ()
    try:
        trainer = NpuTrainer(native_args, model_provider=model_provider, dataloader_provider=dataloader_provider)
        if teacher_callback is not None:
            hooks = attach_stage2_schedule(trainer, teacher_callback, steps)
        trainer.train()
    finally:
        for hook in hooks:
            hook.remove()
        if NpuCheckpointer.stage2_group is not None:
            torch.distributed.destroy_process_group(NpuCheckpointer.stage2_group)
