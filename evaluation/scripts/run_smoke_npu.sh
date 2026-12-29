#!/usr/bin/env bash
# Gate-2 single-card Ascend NPU verification:
#   1) Single-image inference smoke test (docs/minimal_npu_infer.py)
#   2) SDPA vs Eager & 4D Mixed Attention consistency verification
#   3) 10-sample VLMEvalKit end-to-end smoke test across 4 core benchmarks (smoke4)
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: ASCEND_RT_VISIBLE_DEVICES=0 bash evaluation/scripts/run_smoke_npu.sh <HF_STUDENT_CHECKPOINT_DIR>" >&2
  exit 1
fi

CHECKPOINT="$1"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EVAL_DIR}/.." && pwd)"

EVAL_WORKSPACE="${EVAL_WORKSPACE:-/data1/zhangteng/eval_workspace}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${EVAL_WORKSPACE}/venv/bin/python" ]]; then
    PYTHON_BIN="${EVAL_WORKSPACE}/venv/bin/python"
  else
    PYTHON_BIN="/data1/zhangteng/envs/laver-unified-candidate/bin/python"
  fi
fi
export LMUData="${LMUData:-${EVAL_WORKSPACE}/LMUData}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${REPO_ROOT}/src:${EVAL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

WORK_DIR="${WORK_DIR:-${EVAL_WORKSPACE}/outputs/smoke_$(date +%Y%m%d_%H%M%S)}"
MODEL_NAME="${MODEL_NAME:-LaVer_Smoke}"
MAX_SAMPLES="${MAX_SAMPLES:-10}"
CANN_SET_ENV="${CANN_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

if [[ -f "${CANN_SET_ENV}" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "${CANN_SET_ENV}"
  set -u
fi

mkdir -p "${WORK_DIR}" "${LMUData}"

SMOKE_IMG="${WORK_DIR}/smoke_quadrant.png"
"${PYTHON_BIN}" -c "
from pathlib import Path
import sys
sys.path.insert(0, '${EVAL_DIR}')
from verify_npu_consistency import _create_quadrant_test_image
_create_quadrant_test_image(Path('${SMOKE_IMG}'))
"

echo "=================================================================="
echo "[Step 1/3] Running handover minimal_npu_infer.py on npu:0..."
echo "=================================================================="
"${PYTHON_BIN}" "${REPO_ROOT}/docs/minimal_npu_infer.py" \
  --checkpoint "${CHECKPOINT}" \
  --image "${SMOKE_IMG}" \
  --question "Describe the colors in this image in one sentence."

echo "=================================================================="
echo "[Step 2/3] Verifying SDPA vs Eager & 4D Mixed Attention mask..."
echo "=================================================================="
"${PYTHON_BIN}" "${EVAL_DIR}/verify_npu_consistency.py" \
  --checkpoint "${CHECKPOINT}" \
  --image "${SMOKE_IMG}" \
  --output-json "${WORK_DIR}/npu_consistency_report.json"

echo "=================================================================="
echo "[Step 3/3] Running ${MAX_SAMPLES}-sample smoke4 suite via VLMEvalKit..."
echo "=================================================================="
"${PYTHON_BIN}" "${EVAL_DIR}/run_eval.py" \
  --checkpoint "${CHECKPOINT}" \
  --model-name "${MODEL_NAME}" \
  --suite smoke4 \
  --max-samples "${MAX_SAMPLES}" \
  --judge-mode rule \
  --work-dir "${WORK_DIR}" \
  "$@"

"${PYTHON_BIN}" "${EVAL_DIR}/summarize_results.py" \
  --laver-dir "${WORK_DIR}/${MODEL_NAME}" \
  --paper-baseline siglip2_qwen2_5_7b

echo "[SUCCESS] Gate-2 single-card smoke test completed! Artifacts saved to: ${WORK_DIR}"
