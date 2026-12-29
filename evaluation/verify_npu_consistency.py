#!/usr/bin/env python3
"""Gate-2 single-card Ascend NPU verification: SDPA vs Eager consistency & 4D Mixed Attention check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EVAL_ROOT.parent
for _path in (str(REPO_ROOT / "src"), str(EVAL_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from laver_eval.vlm_adapter import generate_laver_response, load_laver_student_runtime


def _create_quadrant_test_image(path: Path, size: int = 384) -> Path:
    """Generate a high-contrast 4-quadrant synthetic image so image patches have distinct features."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    half = size // 2
    draw.rectangle((0, 0, half - 1, half - 1), fill=(220, 40, 40))       # Top-left: Red
    draw.rectangle((half, 0, size - 1, half - 1), fill=(40, 160, 60))    # Top-right: Green
    draw.rectangle((0, half, half - 1, size - 1), fill=(40, 90, 220))    # Bottom-left: Blue
    draw.rectangle((half, half, size - 1, size - 1), fill=(235, 190, 30))  # Bottom-right: Yellow
    draw.ellipse((half - 48, half - 48, half + 48, half + 48), fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    img.save(path, format="PNG")
    return path


def _inspect_prefill_logits_and_mask(
    checkpoint: Path,
    image_path: Path,
    question: str,
    attention: str,
    image_full_attn: bool | None,
    max_new_tokens: int,
    device: str,
) -> dict[str, Any]:
    """Run one prefill forward + greedy decode and capture mask structure & last-token logits."""
    import torch

    from llamafactory.chat.hf_engine import HuggingfaceEngine
    from llamafactory.hparams.generating_args import GeneratingArguments

    model, tokenizer, processor, template, meta = load_laver_student_runtime(
        checkpoint=checkpoint,
        attention=attention,
        image_full_attn=image_full_attn,
        device=device,
    )

    captured_mask_info: dict[str, Any] = {"checked": False}
    backbone = getattr(model, "language_model", None)
    orig_update = getattr(backbone, "_update_causal_mask_image_full_attn", None)

    if callable(orig_update):

        def wrapped_update(
            attention_mask: Any,
            input_tensor: Any,
            cache_position: Any,
            past_key_values: Any,
            output_attentions: bool = False,
            input_ids: Any = None,
        ) -> Any:
            mask = orig_update(
                attention_mask, input_tensor, cache_position, past_key_values, output_attentions, input_ids
            )
            if not captured_mask_info["checked"] and mask is not None and input_ids is not None and mask.ndim == 4:
                image_token_id = getattr(model.config, "image_token_id", None) or getattr(
                    model.config.text_config, "image_token_id", None
                )
                img_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
                txt_positions = (input_ids[0] != image_token_id).nonzero(as_tuple=True)[0]
                bidirectional_vision = False
                causal_text = False
                if len(img_positions) >= 2:
                    first_img = int(img_positions[0].item())
                    last_img = int(img_positions[-1].item())
                    # Earlier vision token attending to later vision token should have 0.0 mask penalty.
                    bidirectional_vision = float(mask[0, 0, first_img, last_img].item()) == 0.0
                if len(txt_positions) >= 2:
                    prev_txt = int(txt_positions[-2].item())
                    last_txt = int(txt_positions[-1].item())
                    if prev_txt < last_txt:
                        causal_text = float(mask[0, 0, prev_txt, last_txt].item()) < -1e4
                captured_mask_info.update(
                    {
                        "checked": True,
                        "mask_shape": list(mask.shape),
                        "num_vision_tokens": int(len(img_positions)),
                        "bidirectional_vision_unmasked": bidirectional_vision,
                        "causal_text_masked": causal_text,
                    }
                )
            return mask

        backbone._update_causal_mask_image_full_attn = wrapped_update

    kwargs, prompt_length = HuggingfaceEngine._process_args(
        model,
        tokenizer,
        processor,
        template,
        GeneratingArguments().to_dict(),
        [{"role": "user", "content": f"<image>\n{question.strip()}"}],
        images=[str(image_path)],
        input_kwargs={"do_sample": False, "max_new_tokens": max_new_tokens},
    )

    forward_inputs = {
        "input_ids": kwargs["inputs"],
        "attention_mask": kwargs["attention_mask"],
        "pixel_values": kwargs["pixel_values"],
    }
    if "image_sizes" in kwargs:
        forward_inputs["image_sizes"] = kwargs["image_sizes"]

    with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16):
        outputs = model(**forward_inputs, use_cache=False, return_dict=True)
        last_logits = outputs.logits[0, -1].detach().float().cpu()

    answer = generate_laver_response(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        template=template,
        images=[str(image_path)],
        prompt_text=f"<image>\n{question.strip()}",
        max_new_tokens=max_new_tokens,
    )

    del outputs, model
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()

    return {
        "runtime_meta": meta,
        "prompt_length": prompt_length,
        "mask_inspection": captured_mask_info,
        "last_logits": last_logits,
        "answer": answer,
    }


def _check_single_layer_sdpa_kernel(device: str) -> dict[str, Any]:
    """Verify single-layer torch_npu SDPA kernel vs FP32-softmax Eager with 4D Mixed Attention mask."""
    import math
    import torch
    import torch.nn.functional as F

    torch.manual_seed(42)
    bsz, n_heads, n_kv_heads, seq_len, head_dim = 1, 28, 4, 256, 128
    q = torch.randn(bsz, seq_len, n_heads, head_dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    k_raw = torch.randn(bsz, seq_len, n_kv_heads, head_dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    v_raw = torch.randn(bsz, seq_len, n_kv_heads, head_dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    k = k_raw[:, :, None, :, :].expand(bsz, n_kv_heads, n_heads // n_kv_heads, seq_len, head_dim).reshape(
        bsz, n_heads, seq_len, head_dim
    )
    v = v_raw[:, :, None, :, :].expand(bsz, n_kv_heads, n_heads // n_kv_heads, seq_len, head_dim).reshape(
        bsz, n_heads, seq_len, head_dim
    )

    pos = torch.arange(seq_len, device=device)
    allowed = pos[:, None] >= pos[None, :]
    is_img = (pos >= 8) & (pos < 200)
    allowed = allowed | (is_img[:, None] & is_img[None, :])
    mask_4d = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.bfloat16, device=device).masked_fill(
        ~allowed, torch.finfo(torch.bfloat16).min
    )

    scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(head_dim) + mask_4d
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16)
    out_eager = torch.matmul(probs, v)
    out_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d, dropout_p=0.0, is_causal=False)

    diff = (out_sdpa.float() - out_eager.float()).abs()
    cos = float(F.cosine_similarity(out_sdpa.float().flatten().unsqueeze(0), out_eager.float().flatten().unsqueeze(0)).item())
    max_diff = float(diff.max().item())
    return {
        "cosine_similarity": round(cos, 8),
        "max_abs_diff": round(max_diff, 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
        "passed": cos >= 0.9999 and max_diff <= 0.05,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local HF student checkpoint directory")
    parser.add_argument("--image", type=Path, default=None, help="Optional local image (auto-generated if omitted)")
    parser.add_argument(
        "--question",
        default="What colors appear in the four quadrants of this image?",
        help="Prompt question for consistency verification",
    )
    parser.add_argument("--device", default="npu:0", help="Target NPU device (default: npu:0)")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--image-full-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--max-logit-diff",
        type=float,
        default=6.0,
        help="Max allowed 55-layer end-to-end BF16 logit diff (SDPA vs Eager)",
    )
    parser.add_argument(
        "--min-cosine-sim",
        type=float,
        default=0.90,
        help="Min required 55-layer end-to-end BF16 final logit cosine similarity",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    import torch
    import torch_npu  # noqa: F401
    import torch.nn.functional as F

    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    kernel_check = _check_single_layer_sdpa_kernel(args.device)

    with tempfile.TemporaryDirectory(prefix="laver_npu_check_") as tmp_dir:
        img_path = args.image.expanduser().resolve() if args.image else _create_quadrant_test_image(Path(tmp_dir) / "quad.png")
        if not img_path.is_file():
            parser.error(f"Image file does not exist: {img_path}")

        print(f"[Consistency] Running SDPA pass on {args.device}...", flush=True)
        sdpa_res = _inspect_prefill_logits_and_mask(
            args.checkpoint,
            img_path,
            args.question,
            attention="sdpa",
            image_full_attn=args.image_full_attn,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )

        print(f"[Consistency] Running Eager pass on {args.device}...", flush=True)
        eager_res = _inspect_prefill_logits_and_mask(
            args.checkpoint,
            img_path,
            args.question,
            attention="eager",
            image_full_attn=args.image_full_attn,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )

    logits_sdpa = sdpa_res["last_logits"]
    logits_eager = eager_res["last_logits"]
    finite_ok = bool(torch.isfinite(logits_sdpa).all().item() and torch.isfinite(logits_eager).all().item())
    max_abs_diff = float((logits_sdpa - logits_eager).abs().max().item())
    mean_abs_diff = float((logits_sdpa - logits_eager).abs().mean().item())
    cos_sim = float(F.cosine_similarity(logits_sdpa.unsqueeze(0), logits_eager.unsqueeze(0)).item())
    top1_sdpa = int(torch.argmax(logits_sdpa).item())
    top1_eager = int(torch.argmax(logits_eager).item())

    mask_check = sdpa_res["mask_inspection"]
    mask_ok = True
    if sdpa_res["runtime_meta"]["effective_image_full_attn"] and mask_check.get("checked"):
        mask_ok = bool(mask_check["bidirectional_vision_unmasked"] and mask_check["causal_text_masked"])

    logits_ok = finite_ok and cos_sim >= args.min_cosine_sim and max_abs_diff <= args.max_logit_diff
    passed = bool(kernel_check["passed"] and mask_ok and logits_ok)

    report = {
        "status": "PASS" if passed else "WARN",
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "device": args.device,
        "effective_image_full_attn": sdpa_res["runtime_meta"]["effective_image_full_attn"],
        "preserve_prefill_mask_patched": sdpa_res["runtime_meta"]["preserve_prefill_mask_patched"],
        "single_layer_sdpa_kernel_check": kernel_check,
        "sdpa_mask_inspection": mask_check,
        "end_to_end_55layer_bf16_metrics": {
            "all_finite": finite_ok,
            "cosine_similarity": round(cos_sim, 6),
            "max_abs_logit_diff": round(max_abs_diff, 6),
            "mean_abs_logit_diff": round(mean_abs_diff, 6),
            "top1_token_id_sdpa": top1_sdpa,
            "top1_token_id_eager": top1_eager,
            "exact_answer_match": sdpa_res["answer"] == eager_res["answer"],
        },
        "answers": {
            "sdpa": sdpa_res["answer"],
            "eager": eager_res["answer"],
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if args.output_json:
        out_path = args.output_json.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
