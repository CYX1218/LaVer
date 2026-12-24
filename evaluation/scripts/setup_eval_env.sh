#!/usr/bin/env bash
# Setup & verify VLMEvalKit + Ascend NPU evaluation workspace without breaking existing torch_npu.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EVAL_DIR}/.." && pwd)"

BASE_PYTHON_BIN="${BASE_PYTHON_BIN:-/data1/zhangteng/envs/laver-unified-candidate/bin/python}"
EVAL_WORKSPACE="${EVAL_WORKSPACE:-/data1/zhangteng/eval_workspace}"
EVAL_VENV_DIR="${EVAL_VENV_DIR:-${EVAL_WORKSPACE}/venv}"
VLMEVALKIT_DIR="${VLMEVALKIT_DIR:-${EVAL_WORKSPACE}/VLMEvalKit}"
VLMEVALKIT_REPO="${VLMEVALKIT_REPO:-https://github.com/open-compass/VLMEvalKit.git}"
LMU_DATA_DIR="${LMUData:-${EVAL_WORKSPACE}/LMUData}"
CANN_SET_ENV="${CANN_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

if [[ -f "${CANN_SET_ENV}" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "${CANN_SET_ENV}"
  set -u
fi

if [[ ! -x "${BASE_PYTHON_BIN}" ]]; then
  echo "[ERROR] Base Python executable not found: ${BASE_PYTHON_BIN}" >&2
  echo "        Override via: BASE_PYTHON_BIN=/path/to/python bash evaluation/scripts/setup_eval_env.sh" >&2
  exit 1
fi

mkdir -p "${EVAL_WORKSPACE}" "${LMU_DATA_DIR}"

if [[ ! -x "${EVAL_VENV_DIR}/bin/python" ]]; then
  echo "[0/4] Creating isolated overlay venv (--system-site-packages) at ${EVAL_VENV_DIR}..."
  "${BASE_PYTHON_BIN}" -m venv --system-site-packages "${EVAL_VENV_DIR}"
fi
PYTHON_BIN="${PYTHON_BIN:-${EVAL_VENV_DIR}/bin/python}"

# Link base venv's site-packages via .pth (since Python venv-from-venv points sys.base_prefix to /usr).
BASE_SITE_PACKAGES="$("${BASE_PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
OVERLAY_SITE_PACKAGES="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [[ -d "${BASE_SITE_PACKAGES}" && "${BASE_SITE_PACKAGES}" != "${OVERLAY_SITE_PACKAGES}" ]]; then
  echo "${BASE_SITE_PACKAGES}" > "${OVERLAY_SITE_PACKAGES}/_laver_base_env.pth"
fi

echo "[1/4] Installing lightweight evaluation dependencies (preserving torch, torch_npu & numpy 1.x)..."
"${PYTHON_BIN}" -m pip install -r "${EVAL_DIR}/requirements-eval.txt"

# Ensure overlay venv did not shadow base numpy 1.x with numpy 2.x
if "${PYTHON_BIN}" -c 'import numpy, sys; sys.exit(0 if int(numpy.__version__.split(".")[0]) >= 2 else 1)' 2>/dev/null; then
  "${PYTHON_BIN}" -m pip uninstall -y numpy
fi

# Provide a lightweight aarch64 decord fallback stub if native decord wheel is unavailable (image benchmarks do not use it)
if [[ -f "${OVERLAY_SITE_PACKAGES}/decord.py" ]] || ! "${PYTHON_BIN}" -c 'import decord; getattr(decord, "__version__", None)' 2>/dev/null; then
  cat > "${OVERLAY_SITE_PACKAGES}/decord.py" <<'PYEOF'
"""Fallback stub for Kunpeng aarch64 environments where decord wheel is unavailable (unused by image benchmarks)."""
class _DecordStub:
    def __call__(self, *args, **kwargs):
        raise RuntimeError("Native decord is required for video benchmarks; LaVer evaluates image benchmarks.")

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _DecordStub()
PYEOF
fi

if [[ ! -d "${VLMEVALKIT_DIR}/.git" ]]; then
  echo "[2/4] Cloning VLMEvalKit into ${VLMEVALKIT_DIR}..."
  git clone --depth 1 "${VLMEVALKIT_REPO}" "${VLMEVALKIT_DIR}"
else
  echo "[2/4] Found existing VLMEvalKit at ${VLMEVALKIT_DIR}"
fi

echo "[3/4] Registering VLMEvalKit in editable mode (--no-deps to protect Ascend packages)..."
"${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation -e "${VLMEVALKIT_DIR}"

echo "[4/4] Verifying Python imports (torch, torch_npu, llamafactory, vlmeval, laver_eval)..."
PYTHONPATH="${REPO_ROOT}/src:${EVAL_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" -c "
import torch
import torch_npu
import llamafactory
import vlmeval
import laver_eval
print('  torch       :', torch.__version__)
print('  torch_npu   :', getattr(torch_npu, '__version__', 'loaded'))
print('  npu_avail   :', torch.npu.is_available(), 'count=', torch.npu.device_count())
print('  vlmeval     :', getattr(vlmeval, '__version__', 'installed'))
print('  laver_eval  :', laver_eval.__version__)
"

cat <<EOF

[SUCCESS] Evaluation environment is ready!
  Recommended exports before running evaluations:
    export LMUData="${LMU_DATA_DIR}"
    export HF_ENDPOINT="\${HF_ENDPOINT:-https://hf-mirror.com}"
EOF
