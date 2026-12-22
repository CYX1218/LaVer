import argparse
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

from cases import CASES
from common import collect_trace, create_run_dir, measure, write_summary


def detect_cann_version():
    candidates = []
    for variable in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        home = os.environ.get(variable)
        if home:
            candidates.append(Path(home) / "aarch64-linux" / "ascend_toolkit_install.info")
            candidates.append(Path(home) / "ascend_toolkit_install.info")
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info"))
    for path in candidates:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            if line.startswith("version="):
                return line.split("=", 1)[1].strip()
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="LaVer 的 CPU 检查与单卡 NPU 算子对照。")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="列出已实现的用例")
    selection.add_argument("--case", choices=CASES, help="选择一个用例")
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu", help="运行设备")
    parser.add_argument("--mode", choices=("check", "bench", "profile"), default="check", help="运行模式")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), help="对照输入精度，CPU 默认 FP32，NPU 默认 BF16")
    parser.add_argument("--rows", type=int, help="对照输入行数，默认取用例的 DEFAULT_SHAPE")
    parser.add_argument("--hidden-size", type=int, help="每行特征长度，默认取用例的 DEFAULT_SHAPE")
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).resolve().parent / "results",
        help="结果目录，默认是脚本旁的 results/",
    )
    args = parser.parse_args(argv)

    if args.list:
        for name, case in CASES.items():
            print(f"{name}  {case.DESCRIPTION} (cpu,npu/check,bench,profile)")
        return 0

    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        parser.exit(2, f"当前 Python 未安装 PyTorch，请按 README 选择解释器。\n{sys.executable}\n")

    npu = None
    device = torch.device("cpu")
    environment = {"cpu_threads": torch.get_num_threads()}
    if args.device == "npu":
        try:
            import torch_npu
        except ModuleNotFoundError as error:
            if error.name != "torch_npu":
                raise
            parser.exit(2, "当前 Python 未安装 TorchNPU，请按 README 选择 NPU 环境。\n")
        npu = torch.npu
        if npu.device_count() != 1:
            parser.exit(2, "单卡实验需要用 ASCEND_RT_VISIBLE_DEVICES 指定一张可用 NPU。\n")
        device = torch.device("npu:0")
        npu.set_device(device)
        environment.update({
            "torch_npu_version": str(torch_npu.__version__),
            "cann_version": detect_cann_version(),
            "device_name": npu.get_device_name(),
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "allow_internal_format": getattr(npu.config, "allow_internal_format", None),
        })

    def synchronize():
        if npu is not None:
            npu.synchronize(device)

    started_at = datetime.now().astimezone()
    print(f"[环境] device={device}  Python={platform.python_version()}  PyTorch={torch.__version__}")
    if npu is not None:
        print(
            f"[昇腾] {environment['device_name']}  TorchNPU={environment['torch_npu_version']}  "
            f"CANN={environment['cann_version']}"
        )
    print(f"[用例] {args.case}  模式={args.mode}")
    case = CASES[args.case]
    rows = args.rows if args.rows is not None else case.DEFAULT_SHAPE[0]
    hidden_size = args.hidden_size if args.hidden_size is not None else case.DEFAULT_SHAPE[1]
    if min(rows, hidden_size) < 1:
        parser.error("输入行数和特征长度必须大于零。")
    checks = case.check(device)
    workload = None
    if npu is not None or args.mode != "check":
        dtype_name = args.dtype or ("bf16" if npu is not None else "fp32")
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
        workload = case.make_workload(device, dtype, (rows, hidden_size))
        if npu is not None:
            checks.extend(case.compare_implementations(workload))

    for check in checks:
        print(
            f"[{check['status']}] {check['name']}  "
            f"最大绝对误差={check['max_abs_error']}  "
            f"最大相对误差={check['max_rel_error']}  "
            f"平均绝对误差={check['mean_abs_error']}"
        )
        if "input" in check:
            print(f"  输入={check['input']}  权重={check['weight']}")
            print(f"  预期={check['expected']}  实际={check['actual']}")
        if check["error"]:
            print(f"  原因={check['error']}")

    passed = all(check["status"] == "PASS" for check in checks)
    summary = {
        "case": args.case,
        "mode": args.mode,
        "device": str(device),
        "status": "PASS" if passed else "FAIL",
        "started_at": started_at.isoformat(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "environment": environment,
        "checks": checks,
    }
    if workload is not None:
        summary["workload"] = {
            "shape": list(workload[0].shape),
            "dtype": str(workload[0].dtype),
            "stride": list(workload[0].stride()),
            "seed": 17,
        }
        if npu is not None:
            summary["workload"]["npu_format"] = torch_npu.get_npu_format(workload[0])
        print(f"[输入] {summary['workload']}")

    run_dir = create_run_dir(args.out_dir, args.case, started_at)
    if passed and args.mode != "check":
        operations = case.benchmark_operations(workload, with_fused=npu is not None)
        if args.mode == "bench":
            measurements = {}
            for phase, implementations in operations.items():
                result = measure(implementations, synchronize, npu)
                measurements[phase] = result
                for name, timing in result["implementations"].items():
                    print(f"[计时] {phase}  {name}  中位数={timing['median_ms']:.6f} ms")
                for name, speedup in result.get("speedups", {}).items():
                    print(f"[对照] {phase}  {name}  加速比={speedup:.2f}x")
            summary["benchmark"] = measurements
        else:
            named_operations = {
                f"{args.case}/{phase}/{name}": operation
                for phase, implementations in operations.items()
                for name, operation in implementations.items()
            }
            summary["traces"] = collect_trace(named_operations, synchronize, run_dir / "trace", args.device)
            for trace in summary["traces"]:
                print(f"[时间线] {run_dir / trace}")

    path = write_summary(run_dir, summary)
    print(f"[汇总] {summary['status']}  {sum(check['status'] == 'PASS' for check in checks)}/{len(checks)}")
    print(f"[结果] {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
