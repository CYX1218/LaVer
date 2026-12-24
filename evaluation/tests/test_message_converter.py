"""Unit tests for VLMEvalKit message conversion, checkpoint validation, and SDPA prefill mask hook."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from laver_eval.vlm_adapter import (
    apply_qwen_sdpa_prefill_patch,
    build_qwen2_5_vl_messages,
    convert_vlmeval_message,
    detect_checkpoint_family,
    validate_student_checkpoint,
)


def test_single_image_and_text_conversion() -> None:
    msg = [
        {"type": "image", "value": "/data1/images/sample.jpg"},
        {"type": "text", "value": "What is shown in this chart?"},
    ]
    images, prompt = convert_vlmeval_message(msg)
    assert images == ["/data1/images/sample.jpg"]
    assert prompt.count("<image>") == 1
    assert "What is shown in this chart?" in prompt


def test_multi_image_interleaved_mmmu_style() -> None:
    msg = [
        {"type": "text", "value": "Compare Figure 1:"},
        {"type": "image", "value": "/tmp/fig1.png"},
        {"type": "text", "value": "with Figure 2 (<image 2>):"},
        {"type": "image", "value": "/tmp/fig2.png"},
        {"type": "text", "value": "Which has higher accuracy?"},
    ]
    images, prompt = convert_vlmeval_message(msg)
    assert images == ["/tmp/fig1.png", "/tmp/fig2.png"]
    assert prompt.count("<image>") == 2
    assert "<image 2>" in prompt


def test_escapes_accidental_literal_image_tag_in_question() -> None:
    msg = [
        {"type": "image", "value": "/tmp/code.png"},
        {"type": "text", "value": "Why did the parser output literal <image> token in this snippet?"},
    ]
    images, prompt = convert_vlmeval_message(msg)
    assert images == ["/tmp/code.png"]
    # Exact placeholder count MUST match len(images) so LlavaPlugin never crashes.
    assert prompt.count("<image>") == 1
    assert "<img_tag>" in prompt


def test_text_only_and_invalid_messages() -> None:
    images, prompt = convert_vlmeval_message("Answer briefly: 2 + 2 = ?")
    assert images == []
    assert prompt == "Answer briefly: 2 + 2 = ?"

    with pytest.raises(ValueError):
        convert_vlmeval_message([])

    with pytest.raises(ValueError):
        convert_vlmeval_message([{"type": "video", "value": "clip.mp4"}])


def test_validate_student_checkpoint_single_and_sharded(tmp_path: Path) -> None:
    ckpt = tmp_path / "student_hf"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "llava", "text_config": {"model_type": "qwen2_5"}}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"stub")
    cfg = validate_student_checkpoint(ckpt)
    assert cfg["model_type"] == "llava"

    # Sharded checkpoint missing one shard should raise ValueError
    sharded = tmp_path / "sharded_hf"
    sharded.mkdir()
    (sharded / "config.json").write_text(
        json.dumps({"model_type": "llava", "text_config": {"model_type": "llama"}}),
        encoding="utf-8",
    )
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"stub1")
    with pytest.raises(ValueError, match="Missing shards"):
        validate_student_checkpoint(sharded)

    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"stub2")
    assert validate_student_checkpoint(sharded)["text_config"]["model_type"] == "llama"


def test_rejects_unexported_stage2_teacher_checkpoint(tmp_path: Path) -> None:
    stage2_raw = tmp_path / "hf_stage2"
    stage2_raw.mkdir()
    (stage2_raw / "config.json").write_text(
        json.dumps({"model_type": "laver", "text_config": {"model_type": "qwen2_5"}}),
        encoding="utf-8",
    )
    (stage2_raw / "model.safetensors").write_bytes(b"stub")
    with pytest.raises(ValueError, match="Expected LaVer LLaVA student export"):
        validate_student_checkpoint(stage2_raw)


def test_qwen_sdpa_prefill_patch_preserves_multitoken_mask() -> None:
    class DummyIds:
        def __init__(self, seq_len: int) -> None:
            self.shape = (1, seq_len)

    class DummyBackbone:
        def __init__(self) -> None:
            self.observed_flags: list[bool] = []

        def _update_causal_mask_image_full_attn(
            self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions=False, input_ids=None
        ):
            self.observed_flags.append(bool(output_attentions))
            return output_attentions

    backbone = DummyBackbone()
    assert apply_qwen_sdpa_prefill_patch(backbone) is True
    # Idempotency check
    assert apply_qwen_sdpa_prefill_patch(backbone) is True

    # Multi-token prefill (seq_len=750) -> forces keep_mask=True
    assert backbone._update_causal_mask_image_full_attn(None, None, None, None, False, DummyIds(750)) is True
    # Single-token decode step (seq_len=1) -> keeps output_attentions=False
    assert backbone._update_causal_mask_image_full_attn(None, None, None, None, False, DummyIds(1)) is False
    assert backbone.observed_flags == [True, False]


def test_detect_checkpoint_family_auto_and_qwen2_5_vl(tmp_path: Path) -> None:
    laver_dir = tmp_path / "laver_ckpt"
    laver_dir.mkdir()
    (laver_dir / "config.json").write_text(
        json.dumps({"model_type": "llava", "text_config": {"model_type": "qwen2_5"}}),
        encoding="utf-8",
    )
    (laver_dir / "model.safetensors").write_bytes(b"stub")
    family, cfg = detect_checkpoint_family(laver_dir, requested_family="auto")
    assert family == "laver"
    assert cfg["model_type"] == "llava"

    qwen_dir = tmp_path / "qwen25vl_ckpt"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2_5_vl", "architectures": ["Qwen2_5_VLForConditionalGeneration"]}),
        encoding="utf-8",
    )
    (qwen_dir / "model.safetensors").write_bytes(b"stub")
    family_q, cfg_q = detect_checkpoint_family(qwen_dir, requested_family="auto")
    assert family_q == "qwen2_5_vl"
    assert cfg_q["model_type"] == "qwen2_5_vl"

    with pytest.raises(ValueError, match="Expected Qwen2.5-VL"):
        detect_checkpoint_family(laver_dir, requested_family="qwen2_5_vl")


def test_build_qwen2_5_vl_messages_ocrbench_and_system() -> None:
    msg = [
        {"role": "system", "type": "text", "value": "Answer concisely."},
        {"type": "image", "value": "/data1/img.png"},
        {"type": "text", "value": "Read the text."},
    ]
    out_std = build_qwen2_5_vl_messages(msg, dataset="POPE")
    assert out_std[0] == {"role": "system", "content": "Answer concisely."}
    assert out_std[1]["role"] == "user"
    assert out_std[1]["content"][0]["image"] == "file:///data1/img.png"
    assert out_std[1]["content"][0]["min_pixels"] == 256 * 28 * 28

    out_ocr = build_qwen2_5_vl_messages(msg, dataset="OCRBench")
    assert out_ocr[1]["content"][0]["min_pixels"] == 10 * 10 * 28 * 28
