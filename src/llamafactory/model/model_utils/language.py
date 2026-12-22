"""Language backbones used by the multimodal training stages."""

import torch
from transformers import LlamaConfig, PretrainedConfig

from ..qwen2_5.configuration_qwen2_5 import Qwen2_5Config


def resolve_text_config(config: PretrainedConfig | dict | None) -> PretrainedConfig:
    if config is None:
        return Qwen2_5Config()
    if isinstance(config, (Qwen2_5Config, LlamaConfig)):
        return config

    values = dict(config) if isinstance(config, dict) else config.to_dict()
    # Stage1 takes the public Qwen2 config, while LaVer exports its custom Qwen2.5 type.
    model_type = values.pop("model_type", "qwen2_5")
    if model_type in ("qwen2", "qwen2_5"):
        return Qwen2_5Config(**values)
    if model_type == "llama":
        return LlamaConfig(**values)
    raise ValueError(f"Unsupported LaVer language model type: {model_type!r}. Supported types: qwen2, qwen2_5, llama.")


def build_language_backbone(config: PretrainedConfig, *, multiaxis_rope: bool = False):
    if isinstance(config, Qwen2_5Config):
        from ..qwen2_5.modeling_qwen2_5 import Qwen2_5Model

        return Qwen2_5Model(config)
    if isinstance(config, LlamaConfig):
        from transformers import LlamaModel

        model = LlamaModel(config)
        if multiaxis_rope:
            from .llama_rope import LlamaMultiaxisRotaryEmbedding

            model.rotary_emb = LlamaMultiaxisRotaryEmbedding(config)
        return model
    raise ValueError(f"Unsupported LaVer language model configuration: {type(config).__name__}.")


def prepare_llama_image_full_attention_mask(input_ids, attention_mask, inputs_embeds, image_token_id):
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("Llama image full attention requires a 2D attention mask matching input_ids.")

    positions = torch.arange(input_ids.shape[1], device=inputs_embeds.device)
    causal = positions[:, None] >= positions[None, :]
    image_tokens = input_ids.to(inputs_embeds.device) == image_token_id
    image_pairs = image_tokens[:, :, None] & image_tokens[:, None, :]
    allowed = causal | image_pairs
    if attention_mask is not None:
        # Keep padding masked and preserve boundaries between packed samples.
        allowed &= (attention_mask[:, :, None] == attention_mask[:, None, :]) & (attention_mask[:, None, :] != 0)

    allowed = allowed.unsqueeze(1)
    return inputs_embeds.new_zeros(allowed.shape).masked_fill_(~allowed, torch.finfo(inputs_embeds.dtype).min)
