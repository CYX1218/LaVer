"""LaVer's image-grid positions with the native Llama rotary frequencies."""

import torch
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding


class LlamaMultiaxisRotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(self, config):
        super().__init__(config)
        pairs = self.inv_freq.numel()
        temporal = pairs // 4
        height = (pairs - temporal) // 2
        self.sections = (temporal, height, pairs - temporal - height)

    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            return super().forward(x, position_ids)
        if position_ids.shape != (3, *x.shape[:2]):
            raise ValueError("Expected [3, batch, sequence] multimodal position IDs.")

        _, batch, sequence = position_ids.shape
        cos, sin = super().forward(x, position_ids.reshape(3 * batch, sequence))

        def select_axes(phase):
            by_axis = phase.reshape(3, batch, sequence, -1)
            # Llama's rotate_half pairs channels across its two mirrored halves.
            chunks = by_axis.split(self.sections * 2, dim=-1)
            return torch.cat([chunk[index % 3] for index, chunk in enumerate(chunks)], dim=-1)

        return select_axes(cos), select_axes(sin)
