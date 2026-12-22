"""Keep LaVer's Stage2 teacher and training schedule in the native FSDP2 workflow."""

from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch

from ..callbacks import TeacherUpdateCallback
from .model_fsdp import keep_image_mask, shard_laver_model


_MODEL_FIELDS = ("global_step", "mask_ratio", "global_mask_ratio", "lambda_laver", "lambda_gram")
_CALLBACK_FIELDS = ("step", "rampup_steps", "ema_steps", "current_momentum")


def _restore_center_dtype(model, training_args):
    if not training_args.load or training_args.load_format == "hf":
        return

    from mindspeed_mm.fsdp.checkpoint.utils import get_checkpoint_name, get_checkpoint_tracker_filename, read_metadata
    from torch.distributed.checkpoint import FileSystemReader

    tracker = get_checkpoint_tracker_filename(training_args.load)
    if not Path(tracker).is_file():
        return  # The native loader handles HF inputs and invalid checkpoint paths.

    iteration, release = read_metadata(tracker)
    checkpoint = get_checkpoint_name(training_args.load, iteration, release)
    entry = FileSystemReader(checkpoint).read_metadata().state_dict_metadata.get("model.laver_loss.center_patch")
    if entry is not None:
        # DCP loads in place. Prepare the promoted center before loading its values.
        loss = model.laver_loss
        loss.center_patch = loss.center_patch.to(dtype=entry.properties.dtype)


def prepare_stage2(model, model_args, finetuning_args, training_args):
    model.config.use_cache = False
    model.fully_shard = MethodType(shard_laver_model, model)
    if model.language_model.config._attn_implementation == "sdpa":
        student_forward = model.language_model.forward

        def forward_student(*args, **kwargs):
            # Stage2 consumes hidden states, while attention outputs trigger eager fallback.
            kwargs["output_attentions"] = False
            return student_forward(*args, **kwargs)

        model.language_model.forward = forward_student
        if model_args.image_full_attn:
            for backbone in (model.language_model, model.teacher_model):
                if hasattr(backbone, "_update_causal_mask_image_full_attn"):
                    keep_image_mask(backbone)

    _restore_center_dtype(model, training_args)
    return TeacherUpdateCallback(model, finetuning_args)


def stage2_state(callback):
    model = callback.model
    loss = model.laver_loss
    return {
        "model": {name: getattr(model, name) for name in _MODEL_FIELDS},
        "callback": {name: getattr(callback, name) for name in _CALLBACK_FIELDS},
        "teacher_temp_schedule": loss.teacher_temp_schedule.tolist(),
        "loss_lambda1": loss.lambda1,
        "loss_lambda2": loss.lambda2,
    }


def restore_stage2_state(callback, state):
    for name in _MODEL_FIELDS:
        setattr(callback.model, name, state["model"][name])
    for name in _CALLBACK_FIELDS:
        setattr(callback, name, state["callback"][name])
    loss = callback.model.laver_loss
    loss.teacher_temp_schedule = np.asarray(state["teacher_temp_schedule"])
    loss.lambda1, loss.lambda2 = state["loss_lambda1"], state["loss_lambda2"]


def attach_stage2_schedule(trainer, callback, max_steps):
    from torch.distributed.tensor import DTensor

    model = callback.model
    for teacher, student in model._teacher_parameter_pairs():
        if (
            not isinstance(teacher, DTensor)
            or not isinstance(student, DTensor)
            or teacher.shape != student.shape
            or teacher.device_mesh != student.device_mesh
            or teacher.placements != student.placements
        ):
            raise ValueError("Stage2 EMA requires matching teacher and student FSDP2 shards.")

    def before_forward(module, _args):
        if module.training:
            callback.on_step_begin(None, None, None)

    def after_step(_optimizer, _args, _kwargs):
        state = SimpleNamespace(global_step=trainer.trainer.iteration + 1, max_steps=max_steps)
        callback.on_step_end(None, state, None)

    return model.register_forward_pre_hook(before_forward), trainer.optimizer.register_step_post_hook(after_step)
