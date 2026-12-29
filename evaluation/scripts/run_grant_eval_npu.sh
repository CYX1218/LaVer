#!/usr/bin/env bash
# Gate-3 & Gate-4 multi-card Ascend NPU distributed benchmark runner & acceptance report generator.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  cat <<EOF >&2
Usage:
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 SUITE=grant_core8 \\
    bash evaluation/scripts/run_grant_eval_npu.sh <HF_STUDENT_CHECKPOINT_DIR> [extra run_eval.py args...]

Environment overrides:
  SUITE             : grant_core8 (default) | paper_full17 | smoke4
  NPROC_PER_NODE    : number of Ascend NPUs to use in parallel (default: 4)
  MODEL_NAME        : identifier for output files (default: LaVer_Ascend_7B)
  MODEL_FAMILY      : auto (default) | laver | qwen2_5_vl
  BASELINE_DIR      : optional path to Ascend Baseline VLMEvalKit output dir
  PAPER_BASELINE    : fallback paper reference when BASELINE_DIR is unset (default: siglip2_qwen2_5_7b)
  JUDGE_MODE        : rule (default, offline) | api (uses OPENAI_API_KEY / OPENAI_API_BASE)
  IMAGE_FULL_ATTN   : auto (default) | true | false
EOF
  exit 1
fi

CHECKPOINT="$1"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EVAL_DIR}/.." && pwd)"

EVAL_WORKSPACE="${EVAL_WORKSPACE:-/data1/zhangteng/eval_workspace}"
BASE_ENV_BIN="/data1/zhangteng/envs/laver-unified-candidate/bin"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${EVAL_WORKSPACE}/venv/bin/python" ]]; then
    PYTHON_BIN="${EVAL_WORKSPACE}/venv/bin/python"
  else
    PYTHON_BIN="${BASE_ENV_BIN}/python"
  fi
fi
if [[ -n "${TORCHRUN_BIN:-}" ]]; then
  TORCHRUN=("${TORCHRUN_BIN}")
else
  # The base torchrun shebang bypasses the overlay venv that contains VLMEvalKit.
  TORCHRUN=("${PYTHON_BIN}" -m torch.distributed.run)
fi

export LMUData="${LMUData:-${EVAL_WORKSPACE}/LMUData}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="${REPO_ROOT}/src:${EVAL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29541}"
SUITE="${SUITE:-grant_core8}"
MODEL_NAME="${MODEL_NAME:-LaVer_Ascend_7B}"
MODEL_FAMILY="${MODEL_FAMILY:-auto}"
JUDGE_MODE="${JUDGE_MODE:-rule}"
ATTENTION="${ATTENTION:-sdpa}"
IMAGE_FULL_ATTN="${IMAGE_FULL_ATTN:-auto}"
WORK_DIR="${WORK_DIR:-${EVAL_WORKSPACE}/outputs/${MODEL_NAME}_${SUITE}}"
BASELINE_DIR="${BASELINE_DIR:-}"
PAPER_BASELINE="${PAPER_BASELINE:-siglip2_qwen2_5_7b}"
CANN_SET_ENV="${CANN_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

if [[ -f "${CANN_SET_ENV}" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "${CANN_SET_ENV}"
  set -u
fi

mkdir -p "${WORK_DIR}" "${LMUData}"

ATTN_FLAG=()
if [[ "${IMAGE_FULL_ATTN}" == "true" ]]; then
  ATTN_FLAG+=(--image-full-attn)
elif [[ "${IMAGE_FULL_ATTN}" == "false" ]]; then
  ATTN_FLAG+=(--no-image-full-attn)
fi

echo "=================================================================="
echo "[LaVer-Eval] Launching ${NPROC_PER_NODE}-NPU evaluation (suite=${SUITE})"
echo "  Checkpoint : ${CHECKPOINT}"
echo "  Work Dir   : ${WORK_DIR}"
echo "  LMUData    : ${LMUData}"
echo "=================================================================="

if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
  "${TORCHRUN[@]}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    "${EVAL_DIR}/run_eval.py" \
    --checkpoint "${CHECKPOINT}" \
    --model-name "${MODEL_NAME}" \
    --model-family "${MODEL_FAMILY}" \
    --suite "${SUITE}" \
    --attention "${ATTENTION}" \
    --judge-mode "${JUDGE_MODE}" \
    --reuse \
    --work-dir "${WORK_DIR}" \
    "${ATTN_FLAG[@]}" \
    "$@"
else
  "${PYTHON_BIN}" "${EVAL_DIR}/run_eval.py" \
    --checkpoint "${CHECKPOINT}" \
    --model-name "${MODEL_NAME}" \
    --model-family "${MODEL_FAMILY}" \
    --suite "${SUITE}" \
    --attention "${ATTENTION}" \
    --judge-mode "${JUDGE_MODE}" \
    --reuse \
    --work-dir "${WORK_DIR}" \
    "${ATTN_FLAG[@]}" \
    "$@"
fi

SUMMARY_ARGS=(--laver-dir "${WORK_DIR}/${MODEL_NAME}")
if [[ -n "${BASELINE_DIR}" ]]; then
  SUMMARY_ARGS+=(--baseline-dir "${BASELINE_DIR}")
elif [[ -n "${PAPER_BASELINE}" ]]; then
  SUMMARY_ARGS+=(--paper-baseline "${PAPER_BASELINE}")
fi

"${PYTHON_BIN}" "${EVAL_DIR}/summarize_results.py" "${SUMMARY_ARGS[@]}"
