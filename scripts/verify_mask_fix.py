#!/usr/bin/env python3
"""CPU verification of SDPA image-full-attention mask fix on synthetic all-ones/unpadded batch."""
import types
from types import SimpleNamespace
import torch
from llamafactory.model.qwen2_5.modeling_qwen2_5 import Qwen2_5Model


def make_dummy():
    d = SimpleNamespace()
    d.config = SimpleNamespace(_attn_implementation="sdpa", sliding_window=None,
                               image_token_id=99, video_token_id=98)
    d.training = True

    def prep(self, attention_mask, **kw):
        return Qwen2_5Model._prepare_4d_causal_attention_mask_with_cache_position_image_full_attn(
            attention_mask, **kw
        )

    d._prepare_4d_causal_attention_mask_with_cache_position_image_full_attn = types.MethodType(prep, d)
    return d


def run_case(padded=False, output_attentions=False):
    d = make_dummy()
    prefix, img, suffix = 5, 729, 39
    length = prefix + img + suffix
    input_ids = torch.tensor([[1] * prefix + [99] * img + [2] * suffix], dtype=torch.long)
    mask = torch.ones(1, length, dtype=torch.long)
    if padded:
        mask[0, -1] = 0
    embeds = torch.zeros(1, length, 8)
    cache_position = torch.arange(length)
    out = Qwen2_5Model._update_causal_mask_image_full_attn(
        d, mask, embeds, cache_position, None, output_attentions, input_ids
    )
    assert out is not None, "mask fix failed: returned None on all-ones batch"
    assert tuple(out.shape) == (1, 1, length, length), out.shape
    min_dtype = torch.finfo(embeds.dtype).min
    # image token queries attend all image tokens bidirectionally
    img_slice = slice(prefix, prefix + img)
    assert torch.all(out[0, 0, img_slice, img_slice] == 0), "image-to-image not bidirectional"
    # non-image queries retain causal behavior on non-image keys
    for q in (0, length - 1):
        for k in (0, length - 1):
            if k > q and not (prefix <= k < prefix + img):
                assert out[0, 0, q, k] == min_dtype, (q, k, out[0, 0, q, k])
    if padded:
        assert torch.all(out[0, 0, :, -1] == min_dtype), "padding column not masked"
    return tuple(out.shape)


print("UNPADDED_4D", run_case(padded=False, output_attentions=False))
print("UNPADDED_4D_OUTPUT_ATTN", run_case(padded=False, output_attentions=True))
print("PADDED_4D", run_case(padded=True, output_attentions=False))
print("PASS mask-fix")
