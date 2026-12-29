"""VLMEvalKit BaseModel adapter for LaVer HuggingFace student checkpoints on Ascend NPU."""

from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
from typing import Any

from .benchmarks import resolve_max_new_tokens

IMAGE_PLACEHOLDER = "<image>"
_ESCAPED_LITERAL_IMAGE_TAG = "<img_tag>"
_IMAGE_SLOT_SENTINEL = "\x00LAVER_IMAGE_SLOT\x00"


def _check_safetensors_complete(ckpt_dir: Path) -> None:
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shards = set(weight_map.values())
    else:
        shards = {"model.safetensors"}

    missing = sorted(shard for shard in shards if not (ckpt_dir / shard).is_file())
    if not shards or missing:
        raise ValueError(
            f"Incomplete Hugging Face safetensors export at {ckpt_dir}. Missing shards: {', '.join(missing)}"
        )


def validate_student_checkpoint(checkpoint: str | Path) -> dict[str, Any]:
    """Verify that a local Hugging Face student directory has valid config and all safetensors shards."""
    ckpt_dir = Path(checkpoint).expanduser().resolve()
    config_path = ckpt_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"Expected a local Hugging Face student export containing config.json at {ckpt_dir}. "
            "If evaluating a MindSpeed-MM DCP checkpoint, export it via scripts/export_mindspeed_student.py first."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_model_type = config.get("text_config", {}).get("model_type")
    if config.get("model_type") != "llava" or text_model_type not in {"qwen2_5", "llama"}:
        raise ValueError(
            f"Expected LaVer LLaVA student export (model_type='llava', text_config.model_type in "
            f"{{'qwen2_5', 'llama'}}), got model_type={config.get('model_type')!r}, "
            f"text_model_type={text_model_type!r}. Note: HF Stage 2 full checkpoints with teacher/vision_head "
            "should be exported to student format or evaluated from Stage 3."
        )

    _check_safetensors_complete(ckpt_dir)
    return config


def detect_checkpoint_family(checkpoint: str | Path, requested_family: str = "auto") -> tuple[str, dict[str, Any]]:
    """Detect and validate checkpoint architecture family ('laver' or 'qwen2_5_vl') from config.json."""
    if requested_family not in {"auto", "laver", "qwen2_5_vl"}:
        raise ValueError(f"Unsupported model_family={requested_family!r}. Choose 'auto', 'laver', or 'qwen2_5_vl'.")

    ckpt_dir = Path(checkpoint).expanduser().resolve()
    config_path = ckpt_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Checkpoint directory is missing config.json: {ckpt_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_type = str(config.get("model_type", "")).lower()
    architectures = str(config.get("architectures", "")).lower()

    if requested_family == "laver" or (requested_family == "auto" and model_type == "llava"):
        return "laver", validate_student_checkpoint(ckpt_dir)

    if requested_family == "qwen2_5_vl" or (
        requested_family == "auto" and (model_type in {"qwen2_5_vl", "qwen2_vl"} or "qwen2_5_vl" in architectures)
    ):
        if model_type not in {"qwen2_5_vl", "qwen2_vl"} and "qwen2_5_vl" not in architectures:
            raise ValueError(
                f"Expected Qwen2.5-VL / Qwen2-VL checkpoint at {ckpt_dir}, got model_type={model_type!r}."
            )
        _check_safetensors_complete(ckpt_dir)
        return "qwen2_5_vl", config

    raise ValueError(
        f"Could not auto-detect supported Ascend evaluation family for {ckpt_dir} "
        f"(model_type={model_type!r}). Supported: LaVer ('llava') or official Qwen2.5-VL ('qwen2_5_vl')."
    )


def convert_vlmeval_message(message: list[dict[str, Any]] | str) -> tuple[list[str], str]:
    """Convert a VLMEvalKit multimodal message into (image_paths, prompt_with_exact_placeholders).

    Guarantees that `prompt.count('<image>') == len(image_paths)` so LLaMA-Factory's `LlavaPlugin`
    never raises a placeholder mismatch error on multi-image benchmarks (e.g., MMMU) or questions
    whose raw text contains a literal `<image>` substring.
    """
    if isinstance(message, str):
        sanitized = message.replace(IMAGE_PLACEHOLDER, _ESCAPED_LITERAL_IMAGE_TAG).strip()
        if not sanitized:
            raise ValueError("Received an empty text prompt.")
        return [], sanitized

    if not isinstance(message, list) or not message:
        raise ValueError(f"Expected non-empty list of message dicts, got {type(message).__name__}.")

    images: list[str] = []
    text_parts: list[str] = []

    for item in message:
        if not isinstance(item, dict) or "type" not in item or "value" not in item:
            raise ValueError(f"Invalid VLMEvalKit message item: {item!r}")
        msg_type = item["type"]
        msg_val = str(item["value"])

        if msg_type == "image":
            img_path = msg_val.strip()
            if not img_path:
                raise ValueError("Received empty image path in VLMEvalKit message.")
            images.append(img_path)
            text_parts.append(_IMAGE_SLOT_SENTINEL)
        elif msg_type == "text":
            # Escape accidental literal '<image>' inside benchmark text while keeping '<image 1>' intact.
            safe_text = msg_val.replace(IMAGE_PLACEHOLDER, _ESCAPED_LITERAL_IMAGE_TAG)
            text_parts.append(safe_text)
        else:
            raise ValueError(f"Unsupported VLMEvalKit modality type: {msg_type!r}")

    joined_parts: list[str] = []
    for part in text_parts:
        if part == _IMAGE_SLOT_SENTINEL:
            joined_parts.append(f"{IMAGE_PLACEHOLDER}\n")
        else:
            joined_parts.append(part)

    prompt = "".join(joined_parts).strip()
    if not prompt:
        raise ValueError("Constructed prompt is empty.")

    placeholder_count = prompt.count(IMAGE_PLACEHOLDER)
    if placeholder_count != len(images):
        raise AssertionError(
            f"Internal placeholder mismatch: {placeholder_count} '<image>' placeholders for {len(images)} images."
        )
    return images, prompt


def apply_qwen_sdpa_prefill_patch(language_model: Any) -> bool:
    """Preserve explicit 4D bidirectional image attention mask during Qwen2.5 SDPA multi-token prefill."""
    if getattr(language_model, "_laver_preserve_prefill_patched", False):
        return True
    update_mask = getattr(language_model, "_update_causal_mask_image_full_attn", None)
    if update_mask is None:
        return False

    def preserve_prefill_mask(
        attention_mask: Any,
        input_tensor: Any,
        cache_position: Any,
        past_key_values: Any,
        output_attentions: bool = False,
        input_ids: Any = None,
    ) -> Any:
        keep_mask = input_ids is not None and input_ids.shape[-1] > 1
        return update_mask(
            attention_mask,
            input_tensor,
            cache_position,
            past_key_values,
            output_attentions or keep_mask,
            input_ids,
        )

    language_model._update_causal_mask_image_full_attn = preserve_prefill_mask
    language_model._laver_preserve_prefill_patched = True
    return True


def load_laver_student_runtime(
    checkpoint: str | Path,
    attention: str = "sdpa",
    image_full_attn: bool | None = None,
    device: str | None = None,
    template_name: str = "llava",
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Load LaVer student model, tokenizer, processor, and template onto the rank-specific NPU device."""
    if attention not in {"sdpa", "eager"}:
        raise ValueError(f"Unsupported NPU attention mode {attention!r}. Choose 'sdpa' or 'eager'.")

    ckpt_dir = Path(checkpoint).expanduser().resolve()
    config = validate_student_checkpoint(ckpt_dir)
    text_config = config["text_config"]
    vision_config = config.get("vision_config", {})

    config_image_full_attn = bool(config.get("image_full_attn", text_config.get("image_full_attn", False)))
    effective_image_full_attn = config_image_full_attn if image_full_attn is None else bool(image_full_attn)

    import torch
    import torch_npu  # noqa: F401

    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments
    from llamafactory.model import load_model, load_tokenizer

    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is visible. Source CANN set_env.sh and verify npu-smi info first.")

    if device is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        target_device = torch.device(f"npu:{local_rank}")
    else:
        target_device = torch.device(device)

    if target_device.type == "npu":
        torch.npu.set_device(target_device)
        torch.npu.config.allow_internal_format = False

    model_args = ModelArguments(
        model_name_or_path=str(ckpt_dir),
        use_laver=False,
        image_full_attn=effective_image_full_attn,
        flash_attn="disabled" if attention == "eager" else attention,
        infer_dtype="bfloat16",
        trust_remote_code=False,
    )
    model_args.device_map = {"": "cpu"}

    runtime = load_tokenizer(model_args)
    if runtime["processor"] is None:
        raise ValueError(f"Checkpoint {ckpt_dir} is missing preprocessor_config.json / image processor.")

    template = get_template_and_fix_tokenizer(runtime["tokenizer"], DataArguments(template=template_name))
    # Prevent transformers >= 4.50 from activating auto Tensor Parallelism when WORLD_SIZE > 1 under torchrun.
    world_size_backup = os.environ.pop("WORLD_SIZE", None)
    try:
        model = load_model(
            runtime["tokenizer"],
            model_args,
            FinetuningArguments(stage="sft", finetuning_type="full"),
            is_trainable=False,
        )
    finally:
        if world_size_backup is not None:
            os.environ["WORLD_SIZE"] = world_size_backup

    patched_prefill = False
    if effective_image_full_attn and attention == "sdpa" and text_config.get("model_type") == "qwen2_5":
        patched_prefill = apply_qwen_sdpa_prefill_patch(model.language_model)

    model = model.to(target_device).eval()
    runtime_meta = {
        "checkpoint": str(ckpt_dir),
        "device": str(target_device),
        "attention": attention,
        "config_image_full_attn": config_image_full_attn,
        "effective_image_full_attn": effective_image_full_attn,
        "preserve_prefill_mask_patched": patched_prefill,
        "text_model_type": text_config.get("model_type"),
        "vision_model_type": vision_config.get("model_type"),
        "template": template_name,
        "dtype": "bfloat16",
    }
    return model, runtime["tokenizer"], runtime["processor"], template, runtime_meta


def generate_laver_response(
    model: Any,
    tokenizer: Any,
    processor: Any,
    template: Any,
    images: list[str],
    prompt_text: str,
    max_new_tokens: int = 512,
) -> str:
    """Run deterministic greedy generation on Ascend NPU using LLaMA-Factory's multimodal preprocessing."""
    import torch

    from llamafactory.chat.hf_engine import HuggingfaceEngine
    from llamafactory.hparams.generating_args import GeneratingArguments

    kwargs, prompt_length = HuggingfaceEngine._process_args(
        model,
        tokenizer,
        processor,
        template,
        GeneratingArguments().to_dict(),
        [{"role": "user", "content": prompt_text}],
        images=images if images else None,
        input_kwargs={"do_sample": False, "max_new_tokens": int(max_new_tokens)},
    )
    device_type = model.device.type if hasattr(model, "device") else "npu"
    with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
        generated = model.generate(**kwargs, use_cache=True, num_beams=1, use_model_defaults=False)
    return tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True).strip()


try:
    from vlmeval.vlm.base import BaseModel as _VLMEvalBaseModel
except ImportError:

    class _VLMEvalBaseModel:  # type: ignore[no-redef]
        """Fallback base class when VLMEvalKit is not installed in local CPU unit-test environments."""

        INSTALL_REQ = False
        INTERLEAVE = True


class LaVerAscendVLM(_VLMEvalBaseModel):
    """VLMEvalKit-compatible Vision-Language Model wrapper for LaVer on Ascend NPU."""

    INSTALL_REQ = False
    INTERLEAVE = True

    def __init__(
        self,
        model_path: str,
        attention: str = "sdpa",
        image_full_attn: bool | None = None,
        max_new_tokens: int = 512,
        device: str | None = None,
        template_name: str = "llava",
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.attention = attention
        self.max_new_tokens = int(max_new_tokens)
        self.verbose = verbose
        self.extra_kwargs = kwargs

        (
            self.model,
            self.tokenizer,
            self.processor,
            self.template,
            self.runtime_meta,
        ) = load_laver_student_runtime(
            checkpoint=self.model_path,
            attention=attention,
            image_full_attn=image_full_attn,
            device=device,
            template_name=template_name,
        )

    def generate_inner(self, message: list[dict[str, Any]], dataset: str | None = None) -> str:
        images, prompt_text = convert_vlmeval_message(message)
        budget = resolve_max_new_tokens(dataset, self.max_new_tokens)
        answer = generate_laver_response(
            self.model,
            self.tokenizer,
            self.processor,
            self.template,
            images=images,
            prompt_text=prompt_text,
            max_new_tokens=budget,
        )
        if self.verbose:
            print(f"[LaVerAscendVLM][{dataset}] images={len(images)} max_tokens={budget} -> {answer[:120]!r}")
        return answer


def build_qwen2_5_vl_messages(
    message: list[dict[str, Any]] | str,
    dataset: str | None = None,
    min_pixels: int | None = 256 * 28 * 28,
    max_pixels: int | None = 1280 * 28 * 28,
) -> list[dict[str, Any]]:
    """Convert a VLMEvalKit message list into Qwen2.5-VL processor chat messages (matching official prompt rules)."""
    if isinstance(message, str):
        return [{"role": "user", "content": [{"type": "text", "text": message}]}]

    if not isinstance(message, list) or not message:
        raise ValueError(f"Expected non-empty list of message dicts, got {type(message).__name__}.")

    system_parts: list[str] = []
    content: list[dict[str, Any]] = []
    for item in message:
        if not isinstance(item, dict) or "type" not in item or "value" not in item:
            raise ValueError(f"Invalid VLMEvalKit message item: {item!r}")
        if item.get("role") == "system":
            system_parts.append(str(item["value"]))
            continue

        msg_type = item["type"]
        msg_val = str(item["value"])
        if msg_type == "image":
            img_ref = msg_val if msg_val.startswith(("http://", "https://", "file://", "data:image;")) else f"file://{msg_val}"
            entry: dict[str, Any] = {"type": "image", "image": img_ref}
            if dataset == "OCRBench":
                # Match VLMEvalKit's official Qwen2.5-VL OCRBench resolution rule.
                entry["min_pixels"] = 10 * 10 * 28 * 28
                if max_pixels is not None:
                    entry["max_pixels"] = max_pixels
            else:
                if min_pixels is not None:
                    entry["min_pixels"] = min_pixels
                if max_pixels is not None:
                    entry["max_pixels"] = max_pixels
            content.append(entry)
        elif msg_type == "text":
            content.append({"type": "text", "text": msg_val})
        else:
            raise ValueError(f"Unsupported VLMEvalKit modality type: {msg_type!r}")

    chat_messages: list[dict[str, Any]] = []
    if system_parts:
        chat_messages.append({"role": "system", "content": "\n".join(system_parts)})
    chat_messages.append({"role": "user", "content": content})
    return chat_messages


try:
    from vlmeval.vlm.qwen2_vl.prompt import Qwen2VLPromptMixin as _Qwen2VLPromptMixin
except ImportError:

    class _Qwen2VLPromptMixin:  # type: ignore[no-redef]
        def __init__(self, use_custom_prompt: bool = True) -> None:
            self._use_custom_prompt = use_custom_prompt


class Qwen2_5VLAscendVLM(_Qwen2VLPromptMixin, _VLMEvalBaseModel):
    """Ascend NPU-native VLMEvalKit adapter for official Qwen2.5-VL / Qwen2-VL benchmark models.

    Bypasses upstream VLMEvalKit's CUDA-only `get_gpu_memory()` assertion and `flash_attention_2`
    hardcoding while preserving the exact official `Qwen2VLPromptMixin` prompt templates and
    `qwen_vl_utils.process_vision_info` image preprocessing.
    """

    INSTALL_REQ = False
    INTERLEAVE = True

    def __init__(
        self,
        model_path: str,
        attention: str = "sdpa",
        max_new_tokens: int = 512,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
        device: str | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        if attention not in {"sdpa", "eager"}:
            raise ValueError(f"Unsupported NPU attention mode {attention!r}. Choose 'sdpa' or 'eager'.")
        _Qwen2VLPromptMixin.__init__(self, use_custom_prompt=True)
        _VLMEvalBaseModel.__init__(self)

        ckpt_dir = Path(model_path).expanduser().resolve()
        _, config = detect_checkpoint_family(ckpt_dir, requested_family="qwen2_5_vl")

        self.model_path = str(ckpt_dir)
        self.attention = attention
        self.max_new_tokens = int(max_new_tokens)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.verbose = verbose
        self.extra_kwargs = kwargs

        import torch
        import torch_npu  # noqa: F401
        from transformers import AutoProcessor

        if not torch.npu.is_available():
            raise RuntimeError("No Ascend NPU is visible. Source CANN set_env.sh and verify npu-smi info first.")

        if device is None:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            target_device = torch.device(f"npu:{local_rank}")
        else:
            target_device = torch.device(device)

        if target_device.type == "npu":
            torch.npu.set_device(target_device)
            torch.npu.config.allow_internal_format = False

        model_type = str(config.get("model_type", "")).lower()
        if model_type == "qwen2_5_vl" or "qwen2_5_vl" in str(config.get("architectures", "")).lower():
            from transformers import Qwen2_5_VLForConditionalGeneration as model_cls
        else:
            from transformers import Qwen2VLForConditionalGeneration as model_cls

        self.processor = AutoProcessor.from_pretrained(self.model_path)
        world_size_backup = os.environ.pop("WORLD_SIZE", None)
        try:
            self.model = model_cls.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                attn_implementation=attention,
            )
        finally:
            if world_size_backup is not None:
                os.environ["WORLD_SIZE"] = world_size_backup

        self.model = self.model.to(target_device).eval()
        self.runtime_meta = {
            "model_family": "qwen2_5_vl",
            "checkpoint": self.model_path,
            "device": str(target_device),
            "attention": attention,
            "model_type": model_type,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "dtype": "bfloat16",
        }

    def generate_inner(self, message: list[dict[str, Any]], dataset: str | None = None) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        chat_messages = build_qwen2_5_vl_messages(
            message,
            dataset=dataset,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        text = self.processor.apply_chat_template([chat_messages], tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info([chat_messages])
        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        budget = resolve_max_new_tokens(dataset, self.max_new_tokens)
        device_type = self.model.device.type if hasattr(self.model, "device") else "npu"
        with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
            generated_ids = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(budget),
                use_cache=True,
            )

        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        response = self.processor.tokenizer.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        if self.verbose:
            print(f"[Qwen2_5VLAscendVLM][{dataset}] max_tokens={budget} -> {response[:120]!r}")
        return response


def register_laver_to_vlmeval(
    model_name: str,
    model_path: str | Path,
    attention: str = "sdpa",
    image_full_attn: bool | None = None,
    max_new_tokens: int = 512,
    verbose: bool = False,
    model_family: str = "auto",
) -> str:
    """Dynamically register a LaVer or Qwen2.5-VL checkpoint into `vlmeval.config.supported_VLM`."""
    from vlmeval.config import supported_VLM

    resolved_family, _ = detect_checkpoint_family(model_path, requested_family=model_family)
    resolved_path = str(Path(model_path).expanduser().resolve())

    if resolved_family == "qwen2_5_vl":
        supported_VLM[model_name] = partial(
            Qwen2_5VLAscendVLM,
            model_path=resolved_path,
            attention=attention,
            max_new_tokens=max_new_tokens,
            verbose=verbose,
        )
    else:
        supported_VLM[model_name] = partial(
            LaVerAscendVLM,
            model_path=resolved_path,
            attention=attention,
            image_full_attn=image_full_attn,
            max_new_tokens=max_new_tokens,
            verbose=verbose,
        )
    return resolved_family
