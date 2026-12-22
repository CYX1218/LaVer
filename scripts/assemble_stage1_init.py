"""Assemble a Stage1 starting model from SigLIP2 or CLIP and Qwen2.5 or Llama weights."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image
from safetensors import safe_open
from transformers import AutoImageProcessor, AutoTokenizer, GenerationConfig

from llamafactory.hparams import FinetuningArguments, ModelArguments
from llamafactory.model import load_model, load_tokenizer
from llamafactory.model.llava.configuration_llava import LlavaConfig
from llamafactory.model.llava.modeling_llava import LlavaForConditionalGeneration
from llamafactory.model.llava.processing_llava import LlavaProcessor


DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets" / "base_models"
VISION_SOURCES = {
    "siglip2": ("google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f", "model.safetensors"),
    "clip": ("openai/clip-vit-large-patch14-336", "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", "pytorch_model.bin"),
}
LANGUAGE_SOURCES = {
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "model*.safetensors"),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674", "model.safetensors"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def language_shard_names(path):
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return ["model.safetensors"]
    names = sorted(set(read_json(index)["weight_map"].values()))
    if not names:
        raise ValueError(f"No weights listed in {index}")
    return names


def vision_weight_file(path, allow_bin):
    weights = path / "model.safetensors"
    return path / "pytorch_model.bin" if allow_bin and not weights.is_file() else weights


def missing_source_files(path, role, allow_bin=False):
    if role == "vision":
        files = (path / "config.json", path / "preprocessor_config.json", vision_weight_file(path, allow_bin))
    else:
        files = tuple(path / name for name in (
            "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
            *language_shard_names(path),
        ))
    return [file.name for file in files if not file.is_file() or file.stat().st_size == 0]


def resolve_source(value, assets_dir, role):
    path = Path(value).expanduser()
    if path.is_dir():
        return path.resolve()
    sources = VISION_SOURCES if role == "vision" else LANGUAGE_SOURCES
    if value not in sources:
        raise FileNotFoundError(f"Unknown --{role} alias or missing local directory: {value}. Supported: {', '.join(sources)}")

    repo_id, revision, weights = sources[value]
    allow_bin = weights == "pytorch_model.bin"
    local = assets_dir / repo_id.rsplit("/", 1)[-1]
    missing = missing_source_files(local, role, allow_bin)
    if not missing:
        print(f"SOURCE_LOCAL role={role} path={local}")
        return local

    options = {
        "repo_id": repo_id,
        "revision": revision,
        "cache_dir": str(assets_dir / ".hf-cache"),
        "allow_patterns": ["*.json", weights] + (["merges.txt", "chat_template.jinja"] if role == "language" else []),
    }
    try:
        cached = Path(snapshot_download(**options, local_files_only=True))
        if not missing_source_files(cached, role, allow_bin):
            print(f"SOURCE_CACHE role={role} path={cached}")
            return cached
    except LocalEntryNotFoundError:
        pass

    print(f"SOURCE_DOWNLOAD role={role} repo={repo_id} revision={revision} missing={','.join(missing)}", flush=True)
    cached = Path(snapshot_download(**options))
    missing = missing_source_files(cached, role, allow_bin)
    if missing:
        raise FileNotFoundError(f"Incomplete snapshot for {repo_id}@{revision}: {', '.join(missing)}")
    return cached


def load_shard(model, path, key_map, expected, loaded):
    with ExitStack() as stack:
        if path.suffix == ".bin":
            shard = torch.load(path, map_location="cpu", weights_only=True)
            get_tensor = shard.__getitem__
        else:
            shard = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            get_tensor = shard.get_tensor
        mapped = {}
        for source_key in shard.keys():
            target_key = key_map(source_key)
            if target_key is None:
                continue
            if target_key in loaded or target_key not in expected:
                raise ValueError(f"Unexpected or duplicate weight: {path.name}:{source_key} -> {target_key}")
            tensor = get_tensor(source_key)
            if tensor.shape != expected[target_key].shape:
                raise ValueError(f"Weight shape mismatch for {target_key}: {tensor.shape} vs {expected[target_key].shape}")
            mapped[target_key] = tensor
        model.load_state_dict(mapped, strict=False, assign=True)
        loaded.update(mapped)
    return len(mapped)


def vision_weight_key(key):
    # The original CLIP archive includes this derived buffer, which is non-persistent now.
    if key == "vision_model.embeddings.position_ids":
        return None
    return f"vision_tower.{key}" if key.startswith("vision_model.") else None


def language_weight_key(key):
    if key.startswith("model."):
        return f"language_model.{key.removeprefix('model.')}"
    if key == "lm_head.weight":
        return key
    raise ValueError(f"Unexpected language weight: {key}")


def verify_reload(path, assembled, visual_tokens, image_tokens, image_size):
    image_token_id = assembled.config.text_config.image_token_id
    model_args = ModelArguments(model_name_or_path=str(path), trust_remote_code=False)
    model_args.compute_dtype = torch.float32
    model_args.device_map = {"": "cpu"}
    tokenizers = load_tokenizer(model_args)
    processor = tokenizers["processor"]
    if processor is None or processor.image_token_id != image_token_id:
        raise ValueError("The saved processor could not reload the expected image token")
    batch = processor(images=Image.new("RGB", (image_size, image_size)), text="<image>\nDescribe the image.",
                      return_tensors="pt")
    token_count = (batch["input_ids"] == image_token_id).sum().item()
    if token_count != image_tokens or tuple(batch["pixel_values"].shape) != (1, 3, image_size, image_size):
        raise ValueError(f"Processor mismatch: image tokens={token_count}, pixels={batch['pixel_values'].shape}")
    print(f"PROCESSOR_OK image_token_id={image_token_id} image_tokens={token_count} pixels={tuple(batch['pixel_values'].shape)}")

    reloaded = load_model(tokenizers["tokenizer"], model_args, FinetuningArguments(finetuning_type="full"))
    for field in visual_tokens:
        if getattr(reloaded.config.text_config, field, None) != getattr(assembled.config.text_config, field):
            raise ValueError(f"Visual token config did not survive reloading: {field}")
    original = assembled.state_dict()
    recovered = reloaded.state_dict()
    if type(reloaded) is not LlavaForConditionalGeneration or original.keys() != recovered.keys():
        raise ValueError(f"Unexpected model class or weights after reloading: {type(reloaded).__name__}")
    for key, tensor in recovered.items():
        if tensor.device.type != "cpu" or not torch.equal(original[key], tensor):
            raise ValueError(f"Weight mismatch after reloading: {key}")
    if assembled.config.text_config.tie_word_embeddings:
        if reloaded.get_input_embeddings().weight is not reloaded.get_output_embeddings().weight:
            raise ValueError("Input and output embeddings no longer share weights after reloading")
        print("TIED_EMBEDDINGS_OK")
    print(f"LAVER_RELOAD_OK class={type(reloaded).__name__} weights={len(recovered)} device=cpu")


def assemble(vision, language, output, seed):
    if output.exists():
        raise FileExistsError(f"Stage1 output already exists: {output}")
    vision_config = read_json(vision / "config.json")["vision_config"]
    text_config = read_json(language / "config.json")
    vision_type = vision_config["model_type"]
    text_type = text_config["model_type"]
    if vision_type not in ("siglip_vision_model", "clip_vision_model") or text_type not in ("qwen2", "llama"):
        raise ValueError("Expected SigLIP2 or CLIP vision weights and Qwen2.5 or Llama text weights")
    if text_type == "qwen2":
        # The custom Qwen attention uses three RoPE sections for 128-dimensional heads.
        head_dim = text_config.get("head_dim", text_config["hidden_size"] // text_config["num_attention_heads"])
        if head_dim != 128 or text_config["tie_word_embeddings"]:
            raise ValueError("Expected Qwen2.5-7B with 128-dimensional attention heads and a separate lm_head")
        text_config["rope_scaling"] = {"rope_type": "default", "mrope_section": [16, 24, 24]}

    tokenizer = AutoTokenizer.from_pretrained(language, local_files_only=True)
    visual_tokens = {
        "image_token_id": "<image>",
        "video_token_id": "<|video_pad|>",
        "vision_start_token_id": "<|vision_start|>",
    }
    added_tokens = ["<image>"]
    if text_type == "llama":
        visual_tokens["vision_end_token_id"] = "<|vision_end|>"
        added_tokens = list(visual_tokens.values())
    tokenizer.add_special_tokens({"additional_special_tokens": added_tokens}, replace_additional_special_tokens=False)
    vocab_size = text_config["vocab_size"]
    if text_type == "llama":
        vocab_size = max(vocab_size, len(tokenizer))
    for field, token in visual_tokens.items():
        token_id = tokenizer.convert_tokens_to_ids(token)
        if tokenizer.encode(token, add_special_tokens=False) != [token_id] or not 0 <= token_id < vocab_size:
            raise ValueError(f"{token} must be a single token within the model vocabulary")
        text_config[field] = token_id
    image_token_id = text_config["image_token_id"]
    if len(tokenizer) > vocab_size:
        raise ValueError("Tokenizer must fit the model vocabulary")
    image_size = vision_config["image_size"]
    patch_size = vision_config["patch_size"]
    image_tokens = (image_size // patch_size) ** 2
    has_cls_token = vision_type == "clip_vision_model"
    feature_strategy = "default" if has_cls_token else "full"
    processor = LlavaProcessor(AutoImageProcessor.from_pretrained(vision, local_files_only=True, use_fast=False),
                               tokenizer, patch_size=patch_size, vision_feature_select_strategy=feature_strategy,
                               num_additional_image_tokens=int(has_cls_token), chat_template=tokenizer.chat_template)
    config = LlavaConfig(vision_config=vision_config, text_config=text_config, image_token_index=image_token_id,
                         image_seq_length=image_tokens, vision_feature_select_strategy=feature_strategy, vision_feature_layer=-2,
                         tie_word_embeddings=text_config["tie_word_embeddings"], pad_token_id=tokenizer.pad_token_id,
                         bos_token_id=text_config.get("bos_token_id"), eos_token_id=text_config.get("eos_token_id"))

    with init_empty_weights(include_buffers=False):
        model = LlavaForConditionalGeneration(config)
    expected = model.state_dict()
    loaded = set()
    count = load_shard(model, vision_weight_file(vision, has_cls_token), vision_weight_key, expected, loaded)
    print(f"VISION_WEIGHTS_LOADED class={type(model.vision_tower).__name__} count={count}")
    for name in language_shard_names(language):
        count = load_shard(model, language / name, language_weight_key, expected, loaded)
        print(f"LANGUAGE_SHARD_LOADED file={name} count={count}")

    new_keys = {key for key in expected if key.startswith("multi_modal_projector.")}
    if config.text_config.tie_word_embeddings:
        if "lm_head.weight" in loaded and not torch.equal(
            model.get_input_embeddings().weight, model.get_output_embeddings().weight
        ):
            raise ValueError("The checkpoint has different input and output weights despite a tied embedding config")
        model.tie_weights()
        new_keys |= {"lm_head.weight"} - loaded
    missing_keys = expected.keys() - loaded - new_keys
    if missing_keys:
        raise ValueError(f"Missing pretrained weights: {sorted(missing_keys)}")
    torch.manual_seed(seed)
    if vocab_size != config.text_config.vocab_size:
        original_vocab_size = config.text_config.vocab_size
        embeddings = model.resize_token_embeddings(vocab_size, mean_resizing=False)
        torch.nn.init.normal_(embeddings.weight[original_vocab_size:], std=config.text_config.initializer_range)
        print(f"VOCAB_RESIZED tokens={vocab_size}")
    model.multi_modal_projector.to_empty(device="cpu")
    model.multi_modal_projector.apply(model._init_weights)
    print(f"PROJECTOR_INITIALIZED seed={seed}")
    model.generation_config = GenerationConfig.from_pretrained(language, local_files_only=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        staged = Path(tmp) / "model"
        model.save_pretrained(staged, max_shard_size="4GB", safe_serialization=True)
        processor.save_pretrained(staged)
        verify_reload(staged, model, visual_tokens, image_tokens, image_size)
        if output.exists():
            raise FileExistsError(f"Stage1 output appeared during assembly: {output}")
        staged.rename(output)
    print(f"STAGE1_INIT_OK path={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", required=True,
                        help=f"Local vision directory or one of: {', '.join(VISION_SOURCES)}.")
    parser.add_argument("--language", required=True,
                        help=f"Local language directory or one of: {', '.join(LANGUAGE_SOURCES)}.")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR,
                        help=f"Local base-model directory and download cache (default: {DEFAULT_ASSETS_DIR}).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    if output.exists():
        parser.error(f"Stage1 output already exists: {output}")
    assets_dir = args.assets_dir.expanduser().resolve()
    vision = resolve_source(args.vision, assets_dir, "vision")
    language = resolve_source(args.language, assets_dir, "language")
    assemble(vision, language, output, args.seed)
