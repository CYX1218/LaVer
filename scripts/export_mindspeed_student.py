#!/usr/bin/env python3
"""Export a MindSpeed-MM native FSDP2 checkpoint to LaVer HF student safetensors."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil


def export_student(checkpoint, template, output):
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_name = "model.safetensors.index.json"
    if not (checkpoint / ".metadata").is_file():
        raise ValueError("Pass the DCP iteration directory containing .metadata.")
    config = json.loads((template / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "llava":
        raise ValueError("Use a matching Stage 1 or Stage 3 HF student export as the template.")
    if not all((template / name).is_file() for name in ("tokenizer_config.json", "preprocessor_config.json")):
        raise ValueError("The template must include its tokenizer and image processor.")

    index = template / index_name
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(template / "model.safetensors", framework="pt") as archive:
            weight_map = dict.fromkeys(archive.keys(), "model.safetensors")

    groups = defaultdict(list)
    for name, filename in weight_map.items():
        if not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", filename):
            raise ValueError(f"Unexpected model shard filename: {filename}")
        groups[filename].append(name)
    if not groups:
        raise ValueError("The template has no student weights.")
    metadata = dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata
    for filename, names in groups.items():
        with safe_open(template / filename, framework="pt") as archive:
            for name in names:
                entry = metadata.get(f"model.{name}")
                if entry is None or tuple(entry.size) != tuple(archive.get_slice(name).get_shape()):
                    raise ValueError(f"DCP and the HF template have different student parameters at {name}.")

    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(f"{output.name}.pending")
    staging.mkdir(parents=True)
    for file in template.iterdir():
        if file.is_file() and file.name != index_name and file.suffix in {".json", ".txt", ".model", ".jinja", ".tiktoken"}:
            shutil.copyfile(file, staging / file.name)

    total_size = 0
    for filename, names in groups.items():
        state = {}
        for name in names:
            entry = metadata[f"model.{name}"]
            state[name] = torch.empty(entry.size, dtype=entry.properties.dtype, device="cpu")
        dcp.load({"model": state}, checkpoint_id=checkpoint)
        total_size += sum(tensor.numel() * tensor.element_size() for tensor in state.values())
        save_file(state, staging / filename, metadata={"format": "pt"})
        del state
        print(f"Wrote {filename} ({len(names)} tensors)", flush=True)

    if index.is_file():
        (staging / index_name).write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2) + "\n",
            encoding="utf-8",
        )
    staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_student(args.checkpoint, args.template, args.output)


if __name__ == "__main__":
    main()
