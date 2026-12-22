"""FSDP2 grouping and image attention for LaVer's multimodal models."""


def shard_laver_model(model, fsdp_plan):
    from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
    from mindspeed_mm.fsdp.utils.dtype import get_dtype
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    options = {
        "mesh": get_parallel_state().get_fsdp_device_mesh(),
        "reshard_after_forward": fsdp_plan.reshard_after_forward,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=get_dtype(fsdp_plan.param_dtype) if fsdp_plan.param_dtype else None,
            reduce_dtype=get_dtype(fsdp_plan.reduce_dtype) if fsdp_plan.reduce_dtype else None,
        ),
    }
    if fsdp_plan.cpu_offload:
        options["offload_policy"] = CPUOffloadPolicy(pin_memory=True)

    vision = model.vision_tower.vision_model
    teacher = getattr(model, "teacher_model", None)
    backbones = [vision.encoder, model.language_model]
    if teacher is not None:
        backbones.append(teacher)

    for backbone in backbones:
        for layer in backbone.layers:
            fully_shard(layer, **options)

    # Keep the frozen vision parameters separate from the FP32 student parameters.
    fully_shard(vision, **options)
    # The outer model reads the language embedding before calling the backbone.
    fully_shard(model.language_model, hook_module=model, **options)
    if teacher is not None:
        fully_shard(teacher, **options)
    fully_shard(model.multi_modal_projector, **options)
    if teacher is not None:
        fully_shard(model.vision_head, **options)
        fully_shard(model.teacher_vision_head, **options)
    fully_shard(model, **options)
    return True


def keep_image_mask(backbone):
    original_mask = backbone._update_causal_mask_image_full_attn

    def explicit_mask(attention_mask, input_tensor, cache_position, past_key_values, output_attentions=False, input_ids=None):
        # Keep the multimodal mask when SDPA would take its pure causal shortcut.
        return original_mask(attention_mask, input_tensor, cache_position, past_key_values, True, input_ids)

    backbone._update_causal_mask_image_full_attn = explicit_mask
