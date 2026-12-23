"""Huawei Ascend NPU distributed runtime initialization and environment fingerprinting."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


def get_dist_info() -> tuple[int, int, int, int]:
    """Return (rank, local_rank, world_size, local_world_size) from torchrun environment."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    return rank, local_rank, world_size, local_world_size


def init_ascend_runtime(
    enable_transfer_to_npu: bool = True,
    dist_timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Initialize torch_npu device binding and HCCL process group for single- or multi-card runs."""
    rank, local_rank, world_size, local_world_size = get_dist_info()

    import torch
    import torch_npu  # noqa: F401  # Registers Ascend NPU device backend.

    transfer_enabled = False
    if enable_transfer_to_npu:
        try:
            from torch_npu.contrib import transfer_to_npu  # noqa: F401

            transfer_enabled = True
        except ImportError:
            transfer_enabled = False

    if not torch.npu.is_available():
        raise RuntimeError(
            "No Ascend NPU device is visible. Source /usr/local/Ascend/ascend-toolkit/set_env.sh "
            "and verify ASCEND_RT_VISIBLE_DEVICES / npu-smi info first."
        )

    visible_count = torch.npu.device_count()
    if local_rank >= visible_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} exceeds visible NPU count ({visible_count}). "
            f"Check ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '<unset>')} "
            f"and --nproc_per_node."
        )

    device_str = f"npu:{local_rank}"
    torch.npu.set_device(device_str)
    torch.npu.config.allow_internal_format = False

    dist_backend = None
    if world_size > 1:
        import torch.distributed as dist

        if not dist.is_initialized():
            dist_backend = os.environ.get("LAVER_EVAL_DIST_BACKEND", "hccl")
            dist.init_process_group(
                backend=dist_backend,
                timeout=timedelta(seconds=int(os.environ.get("DIST_TIMEOUT", str(dist_timeout_sec)))),
            )
        else:
            dist_backend = dist.get_backend()

    return {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "local_world_size": local_world_size,
        "device": device_str,
        "visible_npu_count": visible_count,
        "transfer_to_npu": transfer_enabled,
        "dist_backend": dist_backend,
    }


def dist_barrier() -> None:
    """Synchronize all distributed evaluation ranks if torch.distributed is active."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def finalize_ascend_runtime() -> None:
    """Cleanly tear down HCCL process group on exit."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def _safe_cmd_output(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            args,
            cwd=str(cwd) if cwd else None,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def _detect_cann_version() -> str | None:
    candidates = [
        os.environ.get("ASCEND_TOOLKIT_HOME", ""),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    for base in candidates:
        if not base:
            continue
        base_path = Path(base)
        for rel in ("version.cfg", "acllib/version.info", "opp/version.info"):
            info_file = base_path / rel
            if info_file.is_file():
                try:
                    lines = [
                        line.strip()
                        for line in info_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                        if line.strip() and not line.strip().startswith("#")
                    ]
                    if lines:
                        return lines[0]
                except OSError:
                    continue
    return None


def collect_environment_fingerprint(repo_root: Path) -> dict[str, Any]:
    """Collect reproducible software, hardware, and git metadata for eval_manifest.json."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": _safe_cmd_output(["git", "rev-parse", "HEAD"], cwd=repo_root),
        "git_branch": _safe_cmd_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root),
        "git_dirty": bool(_safe_cmd_output(["git", "status", "--porcelain"], cwd=repo_root)),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "lmu_data": os.environ.get("LMUData"),
        "cann_version": _detect_cann_version(),
    }

    for pkg_name in ("torch", "torch_npu", "transformers", "safetensors", "vlmeval"):
        try:
            module = __import__(pkg_name)
            info[f"{pkg_name}_version"] = getattr(module, "__version__", "installed")
        except ImportError:
            info[f"{pkg_name}_version"] = None

    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available():
            _, local_rank, _, _ = get_dist_info()
            idx = min(local_rank, max(torch.npu.device_count() - 1, 0))
            info["npu_device_count"] = torch.npu.device_count()
            info["npu_device_name"] = torch.npu.get_device_name(idx)
    except Exception:
        pass

    return info
