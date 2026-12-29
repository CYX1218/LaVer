#!/usr/bin/env bash
# Run one HF/DeepSpeed stage per scheduled job. The default is a read-only preflight.
set -euo pipefail

recipe=${1:-}
action=${2:---check}
if [[ ! $recipe =~ ^(baseline|laver)-(stage[123]|full-stage1)$ || $# -gt 2 ||
      ( $action != --check && $action != --train ) ]]; then
    echo "Usage: $0 {baseline|laver}-{stage1|stage2|stage3|full-stage1} [--check|--train]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
config="examples/train_full/ascend/$recipe.yaml"
arm=${recipe%%-*}
stage=${recipe##*-}

: "${LAVER_DATA_ROOT:?Set LAVER_DATA_ROOT to the directory containing stage1, stage2 and stage3}"
: "${LAVER_RUN_ROOT:?Set LAVER_RUN_ROOT to a new output root}"
data="$LAVER_DATA_ROOT/$stage"
output="$LAVER_RUN_ROOT/$arm/$stage"
if [[ $stage == stage1 ]]; then
    model=${LAVER_INIT:?Set LAVER_INIT to the assembled HF model directory}
else
    model="$LAVER_RUN_ROOT/$arm/stage$(( ${stage#stage} - 1 ))"
fi

# The upstream launcher splits torchrun arguments on whitespace.
for path in "$PWD" "$model" "$data" "$output"; do
    if [[ $path != /* || $path =~ [[:space:],] ]]; then
        echo "Use absolute paths without whitespace or commas: $path" >&2
        exit 2
    fi
done
for required in "$config" "$model/config.json" "$data/dataset_info.json" "$data/subset.jsonl"; do
    if [[ ! -s $required ]]; then
        echo "Missing or empty: $required" >&2
        exit 1
    fi
done
if [[ -e $output || -L $output ]]; then
    echo "Choose a fresh output directory: $output" >&2
    exit 1
fi

python -B - "$config" "$data" <<'PY'
import json
import sys
from pathlib import Path

import yaml

recipe, data = map(Path, sys.argv[1:])
config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
registry = json.loads((data / "dataset_info.json").read_text(encoding="utf-8"))
if registry.get(config["dataset"], {}).get("file_name") != "subset.jsonl":
    raise SystemExit("Expected a stage-specific dataset_info.json pointing to subset.jsonl")
if not Path(config["deepspeed"]).is_file():
    raise SystemExit("Missing DeepSpeed config")
PY

export LAVER_ASCEND_CGA_ENABLE=0 LAVER_SUPERVISED_LM_HEAD_ENABLE=0
args=(train "$config" "model_name_or_path=$model" "dataset_dir=$data" "output_dir=$output")
printf 'Preflight OK: %s -> %s\n' "$recipe" "$output"
if [[ $action == --check ]]; then
    exit 0
fi

: "${ASCEND_RT_VISIBLE_DEVICES:?Select four allocated devices}"
: "${MASTER_PORT:?Set a free rendezvous port}"
: "${HCCL_IF_BASE_PORT:?Set an available HCCL port range base}"
if [[ ! $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+(,[0-9]+){3}$ ]]; then
    echo "Expected four comma-separated device IDs" >&2
    exit 2
fi

if [[ $(tr ',' '\n' <<< "$ASCEND_RT_VISIBLE_DEVICES" | sort -u | wc -l) -ne 4 ]]; then
    echo "Device IDs must be distinct" >&2
    exit 2
fi
if ! command -v llamafactory-cli >/dev/null || ! command -v torchrun >/dev/null; then
    echo "Activate the environment containing llamafactory-cli and torchrun" >&2
    exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export ACCELERATE_USE_DEEPSPEED=true FORCE_TORCHRUN=1 NON_MEGATRON=true
unset LOCAL_RANK RANK WORLD_SIZE MIN_NNODES MAX_NNODES RDZV_ID
export NNODES=1 NODE_RANK=0 NPROC_PER_NODE=4 MAX_RESTARTS=0
export MASTER_ADDR=127.0.0.1 MASTER_PORT HCCL_IF_BASE_PORT ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE="$LAVER_RUN_ROOT/.cache/$recipe"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec llamafactory-cli "${args[@]}"
