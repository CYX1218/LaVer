#!/usr/bin/env python3
"""Ascend NPU distributed multimodal evaluation driver for LaVer (powered by VLMEvalKit)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EVAL_ROOT.parent
for _path in (str(REPO_ROOT / "src"), str(EVAL_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from laver_eval.benchmarks import resolve_suite_or_datasets
from laver_eval.npu_runtime import (
    collect_environment_fingerprint,
    dist_barrier,
    finalize_ascend_runtime,
    get_dist_info,
    init_ascend_runtime,
)
from laver_eval.vlm_adapter import (
    LaVerAscendVLM,
    Qwen2_5VLAscendVLM,
    detect_checkpoint_family,
    register_laver_to_vlmeval,
)


def _patch_vlmeval_aarch64_and_download() -> None:
    """Handle OpenXLab SSL chain issues on CentOS/openEuler while preserving VLMEvalKit DATASET_MD5 checks."""
    try:
        import ssl
        import urllib.error
        import urllib.request
        import vlmeval.smp as vlmeval_smp
        import vlmeval.smp.file as vlmeval_file

        orig_download = getattr(vlmeval_file, "download_file", None)
        if callable(orig_download) and not getattr(orig_download, "_laver_ssl_wrapped", False):

            def resilient_download_file(url: str, filename: str | None = None) -> str:
                try:
                    return orig_download(url, filename)
                except Exception as err:
                    # OpenCompass OpenXLab CDN occasionally fails intermediate CA chain checks on openEuler/CentOS;
                    # VLMEvalKit still verifies the exact DATASET_MD5 checksum immediately after download.
                    if "opencompass.openxlab.space" not in url and not isinstance(err, urllib.error.URLError):
                        raise
                    target = filename or url.split("/")[-1]
                    ctx = ssl._create_unverified_context()
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, context=ctx, timeout=120) as resp, open(target, "wb") as out:
                        shutil.copyfileobj(resp, out)
                    return target

            resilient_download_file._laver_ssl_wrapped = True  # type: ignore[attr-defined]
            vlmeval_file.download_file = resilient_download_file
            if hasattr(vlmeval_smp, "download_file"):
                vlmeval_smp.download_file = resilient_download_file
            import vlmeval.dataset.image_base as vlmeval_image_base

            if hasattr(vlmeval_image_base, "download_file"):
                vlmeval_image_base.download_file = resilient_download_file
    except Exception:
        pass


def _resolve_pred_file(pred_root: Path, model_name: str, dataset_name: str) -> Path:
    """Locate or construct the VLMEvalKit prediction file path across VLMEvalKit versions."""
    try:
        import vlmeval.smp as vlmeval_smp

        get_pred_fn = getattr(vlmeval_smp, "get_pred_file_path", None)
        if callable(get_pred_fn):
            sig = inspect.signature(get_pred_fn)
            if "use_env_format" in sig.parameters:
                return Path(get_pred_fn(str(pred_root), model_name, dataset_name, use_env_format=True))
            return Path(get_pred_fn(str(pred_root), model_name, dataset_name))
    except Exception:
        pass

    for ext in (".xlsx", ".tsv", ".csv", ".pkl"):
        candidate = pred_root / f"{model_name}_{dataset_name}{ext}"
        if candidate.is_file():
            return candidate
    return pred_root / f"{model_name}_{dataset_name}.xlsx"


def _apply_subset_limit(dataset: Any, max_samples: int) -> int:
    """Slice dataset.data in-place for rapid smoke testing while keeping paired rows aligned."""
    if not hasattr(dataset, "data") or dataset.data is None:
        return 0
    total = len(dataset.data)
    if max_samples <= 0 or total <= max_samples:
        return total
    # Keep even sample count so paired benchmarks (such as MMVP / MME Yes-No pairs) stay paired.
    limit = max_samples if max_samples % 2 == 0 or max_samples == 1 else max_samples + 1
    limit = min(limit, total)
    dataset.data = dataset.data.iloc[:limit].copy()
    return len(dataset.data)


def _configure_judge_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Build judge_kwargs for dataset.evaluate(), defaulting to offline exact matching when requested."""
    judge_kwargs: dict[str, Any] = {
        "nproc": args.judge_nproc,
        "verbose": args.verbose,
    }
    if args.judge_mode == "rule":
        # Instruct VLMEvalKit to avoid calling external OpenAI Judge APIs where rule matching is supported.
        judge_kwargs["model"] = "exact_matching"
    elif args.judge_model:
        judge_kwargs["model"] = args.judge_model
    return judge_kwargs


def _invoke_infer_data_job(
    infer_fn: Any,
    model: Any,
    pred_root: Path,
    model_name: str,
    dataset: Any,
    dataset_name: str,
    verbose: bool,
    ignore_failed: bool,
) -> Any:
    """Invoke vlmeval.inference.infer_data_job compatibly across VLMEvalKit releases."""
    sig = inspect.signature(infer_fn)
    kwargs: dict[str, Any] = {
        "work_dir": str(pred_root),
        "model_name": model_name,
        "verbose": verbose,
    }
    if "dataset" in sig.parameters:
        kwargs["dataset"] = dataset
    elif "dataset_name" in sig.parameters:
        kwargs["dataset_name"] = dataset_name
    if "api_nproc" in sig.parameters:
        kwargs["api_nproc"] = 1
    if "ignore_failed" in sig.parameters:
        kwargs["ignore_failed"] = ignore_failed
    return infer_fn(model, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to exported LaVer HuggingFace student checkpoint directory",
    )
    parser.add_argument(
        "--model-name",
        default="LaVer_Ascend",
        help="Model identifier used in VLMEvalKit prediction and score filenames",
    )
    parser.add_argument(
        "--model-family",
        choices=("auto", "laver", "qwen2_5_vl"),
        default="auto",
        help="Checkpoint architecture adapter: 'auto' detects LaVer ('llava') or official Qwen2.5-VL ('qwen2_5_vl')",
    )
    parser.add_argument(
        "--suite",
        choices=("smoke4", "grant_core8", "paper_full17"),
        default=None,
        help="Preset benchmark suite (smoke4 | grant_core8 | paper_full17)",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="Explicit benchmark names or aliases (e.g. POPE OCRBench ChatVQA HulluBench CV-Bench-2D)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("./eval_outputs"),
        help="Output directory for predictions, scores, and eval_manifest.json",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "infer", "eval"),
        default="all",
        help="Run both inference & scoring ('all'), inference only ('infer'), or scoring only ('eval')",
    )
    parser.add_argument(
        "--attention",
        choices=("sdpa", "eager"),
        default="sdpa",
        help="Ascend NPU attention implementation (default: sdpa)",
    )
    parser.add_argument(
        "--image-full-attn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override bidirectional vision attention (Mixed Attention); defaults to checkpoint config",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Upper/default token generation budget (per-dataset minimums still apply unless <64)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional sample cap per dataset for rapid smoke verification (0 = full dataset)",
    )
    parser.add_argument(
        "--judge-mode",
        choices=("rule", "api"),
        default="rule",
        help="Scoring mode: 'rule' forces offline exact matching; 'api' uses OPENAI_API_KEY/BASE Judge",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional Judge model name when --judge-mode=api (e.g. gpt-4o-mini or Qwen2.5-7B-Instruct)",
    )
    parser.add_argument("--judge-nproc", type=int, default=4, help="Parallel threads for scoring/judge")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing prediction files if present")
    parser.add_argument("--ignore-failed", action="store_true", help="Continue on individual sample failures")
    parser.add_argument("--dist-timeout", type=int, default=3600, help="HCCL distributed barrier timeout (seconds)")
    parser.add_argument("--verbose", action="store_true", help="Print per-sample generation logs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = resolve_suite_or_datasets(args.suite, args.data)
    ckpt_dir = args.checkpoint.expanduser().resolve()
    resolved_family, ckpt_config = detect_checkpoint_family(ckpt_dir, requested_family=args.model_family)

    rank, local_rank, world_size, _ = get_dist_info()
    runtime_info: dict[str, Any] = {"mode": args.mode, "rank": rank, "world_size": world_size}

    if args.mode in {"all", "infer"}:
        runtime_info = init_ascend_runtime(
            enable_transfer_to_npu=True,
            dist_timeout_sec=args.dist_timeout,
        )

    try:
        _patch_vlmeval_aarch64_and_download()
        try:
            from vlmeval.dataset import build_dataset
            from vlmeval.inference import infer_data_job
        except ImportError as exc:
            raise RuntimeError(
                "VLMEvalKit (`vlmeval`) is not installed in the current Python environment. "
                "Run `bash evaluation/scripts/setup_eval_env.sh` first."
            ) from exc

        work_dir = args.work_dir.expanduser().resolve()
        pred_root = work_dir / args.model_name
        if rank == 0:
            pred_root.mkdir(parents=True, exist_ok=True)
        if world_size > 1 and args.mode in {"all", "infer"}:
            dist_barrier()

        register_laver_to_vlmeval(
            model_name=args.model_name,
            model_path=ckpt_dir,
            attention=args.attention,
            image_full_attn=args.image_full_attn,
            max_new_tokens=args.max_new_tokens,
            verbose=args.verbose,
            model_family=resolved_family,
        )

        vlm_instance: LaVerAscendVLM | Qwen2_5VLAscendVLM | None = None
        if args.mode in {"all", "infer"}:
            if resolved_family == "qwen2_5_vl":
                vlm_instance = Qwen2_5VLAscendVLM(
                    model_path=str(ckpt_dir),
                    attention=args.attention,
                    max_new_tokens=args.max_new_tokens,
                    device=f"npu:{local_rank}",
                    verbose=args.verbose,
                )
            else:
                vlm_instance = LaVerAscendVLM(
                    model_path=str(ckpt_dir),
                    attention=args.attention,
                    image_full_attn=args.image_full_attn,
                    max_new_tokens=args.max_new_tokens,
                    device=f"npu:{local_rank}",
                    verbose=args.verbose,
                )
            if rank == 0:
                print(
                    f"[LaVer-Eval] Loaded {args.model_name} (family={resolved_family}) across {world_size} NPU(s): "
                    f"{json.dumps(vlm_instance.runtime_meta, ensure_ascii=False)}",
                    flush=True,
                )

        judge_kwargs = _configure_judge_kwargs(args)
        dataset_records: list[dict[str, Any]] = []
        run_started_at = datetime.now(timezone.utc).isoformat()
        total_t0 = time.monotonic()

        for ds_name in datasets:
            ds_t0 = time.monotonic()
            if rank == 0:
                print(f"\n[LaVer-Eval] >>> Starting benchmark: {ds_name}", flush=True)

            # Rank zero populates the shared TSV and *_local.tsv caches before other readers.
            distributed = world_size > 1 and args.mode in {"all", "infer"}
            if distributed and rank != 0:
                dist_barrier()
            dataset = build_dataset(ds_name)
            if distributed and rank == 0:
                dist_barrier()
            if dataset is None:
                raise ValueError(
                    f"VLMEvalKit failed to build dataset {ds_name!r}. Check dataset name or VLMEvalKit version."
                )

            num_samples = len(dataset.data) if hasattr(dataset, "data") and dataset.data is not None else 0
            if args.max_samples > 0:
                num_samples = _apply_subset_limit(dataset, args.max_samples)
                if rank == 0:
                    print(f"[LaVer-Eval] Subset mode active: sliced {ds_name} to {num_samples} samples.", flush=True)

            result_file = _resolve_pred_file(pred_root, args.model_name, ds_name)
            if not args.reuse and rank == 0 and args.mode in {"all", "infer"}:
                if result_file.is_file():
                    backup = result_file.with_suffix(result_file.suffix + ".bak")
                    shutil.move(str(result_file), str(backup))
            if world_size > 1 and args.mode in {"all", "infer"}:
                dist_barrier()

            infer_sec = 0.0
            if args.mode in {"all", "infer"}:
                if args.reuse and result_file.is_file():
                    if rank == 0:
                        print(f"[LaVer-Eval] Reusing existing prediction file: {result_file}", flush=True)
                else:
                    t_infer = time.monotonic()
                    _invoke_infer_data_job(
                        infer_data_job,
                        model=vlm_instance,
                        pred_root=pred_root,
                        model_name=args.model_name,
                        dataset=dataset,
                        dataset_name=ds_name,
                        verbose=args.verbose,
                        ignore_failed=args.ignore_failed,
                    )
                    if world_size > 1:
                        dist_barrier()
                    infer_sec = round(time.monotonic() - t_infer, 3)

            eval_sec = 0.0
            eval_summary: Any = None
            result_file = _resolve_pred_file(pred_root, args.model_name, ds_name)
            if rank == 0 and args.mode in {"all", "eval"}:
                if not result_file.is_file():
                    raise FileNotFoundError(
                        f"Prediction file not found for {ds_name}: expected {result_file}"
                    )
                t_eval = time.monotonic()
                raw_eval = dataset.evaluate(str(result_file), **judge_kwargs)
                eval_sec = round(time.monotonic() - t_eval, 3)
                if hasattr(raw_eval, "to_dict"):
                    eval_summary = raw_eval.to_dict()
                elif isinstance(raw_eval, (dict, list, str, int, float)):
                    eval_summary = raw_eval
                else:
                    eval_summary = str(raw_eval)
                print(f"[LaVer-Eval] <<< Finished {ds_name} in {round(time.monotonic() - ds_t0, 2)}s", flush=True)

            if world_size > 1 and args.mode in {"all", "infer"}:
                dist_barrier()

            if rank == 0:
                samples_per_sec = round(num_samples / infer_sec, 3) if infer_sec > 0 and num_samples > 0 else None
                dataset_records.append(
                    {
                        "dataset": ds_name,
                        "num_samples": num_samples,
                        "prediction_file": str(result_file),
                        "infer_seconds": infer_sec,
                        "eval_seconds": eval_sec,
                        "samples_per_second": samples_per_sec,
                        "eval_result_preview": eval_summary,
                    }
                )

        if rank == 0:
            manifest = {
                "model_name": args.model_name,
                "model_family": resolved_family,
                "checkpoint": str(ckpt_dir),
                "checkpoint_model_type": ckpt_config.get("model_type"),
                "suite": args.suite,
                "datasets": datasets,
                "mode": args.mode,
                "max_samples": args.max_samples,
                "judge_mode": args.judge_mode,
                "judge_model": args.judge_model or ("exact_matching" if args.judge_mode == "rule" else "default"),
                "decoding": {
                    "do_sample": False,
                    "num_beams": 1,
                    "default_max_new_tokens": args.max_new_tokens,
                },
                "runtime": {**runtime_info, **vlm_instance.runtime_meta} if vlm_instance is not None else runtime_info,
                "environment": collect_environment_fingerprint(REPO_ROOT),
                "started_at_utc": run_started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_wall_seconds": round(time.monotonic() - total_t0, 3),
                "benchmarks": dataset_records,
            }
            manifest_path = pred_root / "eval_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"\n[LaVer-Eval] Wrote provenance manifest: {manifest_path}", flush=True)

        return 0
    finally:
        if args.mode in {"all", "infer"}:
            finalize_ascend_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
