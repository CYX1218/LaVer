import json
import os
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter


def compare_tensors(actual, expected, *, atol, rtol, include_values=True):
    import torch

    actual_values = actual.detach().cpu()
    expected_values = expected.detach().cpu()
    actual_finite = bool(torch.isfinite(actual_values).all())
    expected_finite = bool(torch.isfinite(expected_values).all())

    error = None
    if actual_finite and expected_finite:
        if actual.device != expected.device:
            error = f"设备不同。实际为 {actual.device}，预期为 {expected.device}。"
        else:
            try:
                torch.testing.assert_close(actual_values, expected_values, atol=atol, rtol=rtol)
            except AssertionError as mismatch:
                error = str(mismatch)
    else:
        error = "实际值或预期值含 NaN/Inf。"

    max_abs_error = None
    max_rel_error = None
    mean_abs_error = None
    if actual_finite and expected_finite and actual.shape == expected.shape and actual.numel():
        differences = (actual_values.double() - expected_values.double()).abs()
        max_abs_error = differences.max().item()
        mean_abs_error = differences.mean().item()
        # 相对误差按 |实际-预期| / max(|预期|, 1e-12) 计算；判定仍以 assert_close 为准。
        denominator = expected_values.double().abs().clamp_min(1e-12)
        max_rel_error = (differences / denominator).max().item()

    result = {
        "status": "FAIL" if error else "PASS",
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "mean_abs_error": mean_abs_error,
        "atol": atol,
        "rtol": rtol,
        "error": error,
    }
    if include_values:
        result["actual"] = actual_values.tolist() if actual_finite else None
        result["expected"] = expected_values.tolist() if expected_finite else None
    return result


def create_run_dir(output_dir, case, started_at):
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{started_at:%Y%m%dT%H%M%S}-{case}-"
    return Path(mkdtemp(prefix=prefix, dir=output_dir))


def write_summary(run_dir, summary):
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary_path


def measure(operations, synchronize, npu=None):
    warmup_calls = 10
    sample_count = 30
    calls_per_sample = 5
    operations = list(operations.items())
    samples = {name: [] for name, _ in operations}

    for _, operation in operations:
        for _ in range(warmup_calls):
            operation()
        synchronize()

    for index in range(sample_count):
        ordered = operations if index % 2 == 0 else reversed(operations)
        for name, operation in ordered:
            synchronize()
            start = perf_counter()
            for _ in range(calls_per_sample):
                operation()
            synchronize()
            samples[name].append((perf_counter() - start) * 1000 / calls_per_sample)

    results = {}
    for name, operation in operations:
        timings = samples[name]
        results[name] = {
            "median_ms": median(timings),
            "min_ms": min(timings),
            "max_ms": max(timings),
            "samples_ms": timings,
        }
        if npu is not None:
            synchronize()
            before_bytes = npu.memory_allocated()
            npu.reset_peak_memory_stats()
            operation()
            synchronize()
            peak_bytes = npu.max_memory_allocated()
            results[name]["memory"] = {
                "before_bytes": before_bytes,
                "peak_allocated_bytes": peak_bytes,
                "peak_increase_bytes": peak_bytes - before_bytes,
            }

    result = {
        "warmup_calls": warmup_calls,
        "sample_count": sample_count,
        "calls_per_sample": calls_per_sample,
        "implementations": results,
    }
    if "reference" in results:
        speedups = {
            name: results["reference"]["median_ms"] / timings["median_ms"]
            for name, timings in results.items()
            if name != "reference" and timings["median_ms"] > 0
        }
        if speedups:
            result["speedups"] = speedups
    return result


def collect_trace(operations, synchronize, trace_dir, device):
    import torch

    trace_dir.mkdir()
    for operation in operations.values():
        operation()
    synchronize()

    if device == "npu":
        from torch_npu import profiler

        session = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=0, active=2, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(str(trace_dir)),
            record_shapes=True,
        )
    else:
        session = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)

    with session:
        for _ in range(2):
            for name, operation in operations.items():
                synchronize()
                with torch.profiler.record_function(name):
                    operation()
            synchronize()
            session.step()

    if device == "cpu":
        # Windows 的 Kineto 导出在包含中文的绝对路径下可能失败。
        original_dir = Path.cwd()
        try:
            os.chdir(trace_dir)
            session.export_chrome_trace("cpu_trace.json")
        finally:
            os.chdir(original_dir)
    traces = sorted(trace_dir.rglob("*trace*.json"))
    if not traces:
        raise RuntimeError(f"未找到已导出的时间线。目录为 {trace_dir}")
    return [path.relative_to(trace_dir.parent).as_posix() for path in traces]
