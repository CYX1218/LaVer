#!/usr/bin/env bash
set -euo pipefail

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  echo "ASCEND_HOME_PATH 未设置，请先执行 source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bisheng -x asc --npu-arch=dav-2201 -fPIC -O2 -shared \
  -o "$script_dir/libcga_postprocess.so" "$script_dir/cga_postprocess.asc" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/include" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/tikcpp/tikcfw" \
  -L"$ASCEND_HOME_PATH/lib64"
bisheng -x asc --npu-arch=dav-2201 -fPIC -O2 -shared \
  -o "$script_dir/libcga_normalize.so" "$script_dir/cga_normalize.asc" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/include" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/tikcpp/tikcfw" \
  -L"$ASCEND_HOME_PATH/lib64"
echo "$script_dir/libcga_postprocess.so"
echo "$script_dir/libcga_normalize.so"
