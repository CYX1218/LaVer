#!/usr/bin/env python3
"""Generate one answer from a LaVer Hugging Face student export on npu:0."""

import argparse
import json
from pathlib import Path


def read_checkpoint(checkpoint):
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise ValueError("Expected a local Hugging Face export containing config.json. Export DCP first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "llava" or config.get("text_config", {}).get("model_type") not in {
        "qwen2_5", "llama"
    }:
        raise ValueError("Expected the LaVer fork's LLaVA student export. Export the Stage 2 student before inference.")

    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = set(weight_map.values())
    else:
        shards = {"model.safetensors"}
    missing = sorted(shard for shard in shards if not (checkpoint / shard).is_file())
    if not shards or missing:
        raise ValueError(f"Incomplete Hugging Face safetensors export. Missing shards: {', '.join(missing)}")
    return config


def load_runtime(checkpoint, attention="sdpa", image_full_attn=None):
    """Load the student, processor and template once per evaluation process."""
    checkpoint = Path(checkpoint).resolve()
    config = read_checkpoint(checkpoint)
    text_config = config["text_config"]
    if image_full_attn is None:
        image_full_attn = bool(config.get("image_full_attn", text_config.get("image_full_attn", False)))

    import torch
    import torch_npu  # noqa: F401  # Registers the NPU backend.

    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments
    from llamafactory.model import load_model, load_tokenizer

    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is visible. Source CANN set_env.sh and select a device first.")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = False
    model_args = ModelArguments(
        model_name_or_path=str(checkpoint),
        use_laver=False,
        image_full_attn=image_full_attn,
        flash_attn="disabled" if attention == "eager" else attention,
        infer_dtype="bfloat16",
        trust_remote_code=False,
    )
    model_args.device_map = {"": "cpu"}
    runtime = load_tokenizer(model_args)
    if runtime["processor"] is None:
        raise ValueError("The checkpoint must include the saved image processor.")
    template = get_template_and_fix_tokenizer(runtime["tokenizer"], DataArguments(template="llava"))
    model = load_model(
        runtime["tokenizer"], model_args, FinetuningArguments(stage="sft", finetuning_type="full"), is_trainable=False
    )

    if image_full_attn and attention == "sdpa" and text_config["model_type"] == "qwen2_5":
        backbone = model.language_model
        update_mask = backbone._update_causal_mask_image_full_attn

        def preserve_prefill_mask(
            attention_mask, input_tensor, cache_position, past_key_values, output_attentions=False, input_ids=None
        ):
            # SDPA otherwise drops the all-ones padding mask and loses the image block during prefill.
            keep_mask = input_ids is not None and input_ids.shape[-1] > 1
            return update_mask(
                attention_mask, input_tensor, cache_position, past_key_values, output_attentions or keep_mask, input_ids
            )

        backbone._update_causal_mask_image_full_attn = preserve_prefill_mask

    return model.to(device).eval(), runtime["tokenizer"], runtime["processor"], template


def answer_image(model, tokenizer, processor, template, image, question, max_new_tokens=32):
    """Apply the training template and return only the generated continuation."""
    from llamafactory.chat.hf_engine import HuggingfaceEngine
    from llamafactory.hparams.generating_args import GeneratingArguments
    import torch

    question = question.strip()
    if not question or question.count("<image>") > 1:
        raise ValueError("Pass one question and at most one <image> placeholder.")
    kwargs, prompt_length = HuggingfaceEngine._process_args(
        model,
        tokenizer,
        processor,
        template,
        GeneratingArguments().to_dict(),
        [{"role": "user", "content": question}],
        images=[str(image)],
        input_kwargs={"do_sample": False, "max_new_tokens": max_new_tokens},
    )
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        generated = model.generate(**kwargs, use_cache=True, num_beams=1, use_model_defaults=False)
    return tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local HF student directory")
    parser.add_argument("--image", required=True, type=Path, help="Local image file")
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--image-full-attn", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if not args.image.is_file() or args.max_new_tokens < 1:
        parser.error("Provide an existing image and a positive --max-new-tokens.")
    try:
        runtime = load_runtime(args.checkpoint, args.attention, args.image_full_attn)
        print(answer_image(*runtime, args.image.resolve(), args.question, args.max_new_tokens))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
