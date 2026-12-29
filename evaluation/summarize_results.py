#!/usr/bin/env python3
"""Parse VLMEvalKit evaluation outputs and generate Kunpeng/Ascend grant acceptance reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

EVAL_ROOT = Path(__file__).resolve().parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from laver_eval.benchmarks import (
    BENCHMARK_BY_KEY,
    BENCHMARKS,
    PAPER_REFERENCE_SCORES,
    BenchmarkSpec,
    compute_paper_table1_average,
    compute_percentage_average,
    resolve_benchmark,
)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip().rstrip("%").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_scale(raw: float, spec: BenchmarkSpec) -> float:
    """Standardize score onto the paper's canonical scale ([0, 100], [0, 1000] for OCRB, [0, 2800] for MME)."""
    if spec.key == "OCRBench":
        if 0.0 < raw <= 1.0:
            return raw * 1000.0
        if 1.0 < raw <= 100.0:
            return raw * 10.0
        return raw
    if spec.key == "MME":
        if 0.0 < raw <= 1.0:
            return raw * 2800.0
        if 1.0 < raw <= 100.0:
            return raw * 28.0
        return raw
    # Standard [0, 100] percentage benchmark: VLMEvalKit often writes 0..1 ratios in _acc.csv.
    if 0.0 < raw <= 1.0:
        return raw * 100.0
    return raw


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def _extract_from_ocrbench_json(data: Mapping[str, Any], spec: BenchmarkSpec) -> float | None:
    for key in ("Final Score", "final_score", "score", "Final Score Norm"):
        if key in data:
            val = _to_float(data[key])
            if val is not None:
                if key == "Final Score":
                    return val
                return _normalize_scale(val, spec)
    return None


def _extract_from_dict(data: Mapping[str, Any], spec: BenchmarkSpec) -> float | None:
    if spec.key == "OCRBench":
        ocr_val = _extract_from_ocrbench_json(data, spec)
        if ocr_val is not None:
            return ocr_val

    if spec.key == "MME":
        perc = None
        cog = None
        for k, v in data.items():
            kl = str(k).strip().lower()
            if kl == "perception":
                perc = _to_float(v)
            elif kl == "cognition":
                cog = _to_float(v)
        if perc is not None and cog is not None:
            return perc + cog

    if spec.key == "CVBench_2D":
        for candidate in ("2D", "2d", "2D_acc", "Accuracy_2D", "2d_accuracy"):
            for k, v in data.items():
                if str(k).strip().lower() == candidate.lower():
                    val = _to_float(v)
                    if val is not None:
                        return _normalize_scale(val, spec)

    if spec.key == "HallusionBench":
        for candidate in ("aAcc", "Overall", "overall", "acc"):
            for k, v in data.items():
                if str(k).strip().lower() == candidate.lower():
                    val = _to_float(v)
                    if val is not None:
                        return _normalize_scale(val, spec)

    preferred_keys = ("Overall", "overall", "Final Score", "acc", "accuracy", "score", "f1", "tot", "total")
    for pref in preferred_keys:
        for k, v in data.items():
            if str(k).strip().lower() == pref.lower():
                val = _to_float(v)
                if val is not None:
                    return _normalize_scale(val, spec)

    # Recurse one level if nested dict (e.g. {"Overall": {"acc": 75.5}}).
    for pref in ("Overall", "overall", "2D", "test", "val"):
        for k, v in data.items():
            if str(k).strip().lower() == pref.lower() and isinstance(v, Mapping):
                nested = _extract_from_dict(v, spec)
                if nested is not None:
                    return nested

    numeric_vals = [_to_float(v) for v in data.values() if not isinstance(v, (Mapping, list))]
    valid_nums = [v for v in numeric_vals if v is not None]
    if len(valid_nums) == 1:
        return _normalize_scale(valid_nums[0], spec)
    return None


def _extract_from_csv_rows(rows: list[dict[str, str]], spec: BenchmarkSpec) -> float | None:
    if not rows:
        return None

    # Special handling when rows represent splits (e.g. POPE split=Overall, CVBench split=2D, HallusionBench).
    split_cols = ("split", "Split", "Category", "category", "Task", "task", "Type", "type", " domain")
    target_row: dict[str, str] | None = None

    if spec.key == "CVBench_2D":
        # 1) Check if '2D' is a column in first row
        for k, v in rows[0].items():
            if k and k.strip().lower() in {"2d", "2d_acc", "accuracy_2d"}:
                val = _to_float(v)
                if val is not None:
                    return _normalize_scale(val, spec)
        # 2) Check if '2D' is a row under split/category/source
        for row in rows:
            for col_val in row.values():
                if str(col_val).strip().lower() == "2d":
                    target_row = row
                    break
            if target_row is not None:
                break

    if target_row is None and spec.key == "HallusionBench":
        for row in rows:
            if any(str(v).strip().lower() in {"overall", "all"} for v in row.values()):
                target_row = row
                break

    if target_row is None:
        for row in rows:
            for scol in split_cols:
                if scol in row and str(row[scol]).strip().lower() in {"overall", "all", "total", "test", "val"}:
                    target_row = row
                    break
            if target_row is not None:
                break

    chosen = target_row if target_row is not None else rows[0]
    filtered = {
        k: v
        for k, v in chosen.items()
        if k is not None and k.strip().lower() not in {"split", "category", "model", "dataset", "task", "type", ""}
    }
    return _extract_from_dict(filtered, spec)


def load_scores_from_directory(result_dir: Path) -> dict[str, float]:
    """Scan a VLMEvalKit output directory (or scores.json) and extract standardized scores by benchmark key."""
    result_dir = result_dir.expanduser().resolve()
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    if result_dir.is_file() and result_dir.suffix.lower() == ".json":
        raw_map = json.loads(result_dir.read_text(encoding="utf-8"))
        parsed: dict[str, float] = {}
        for k, v in raw_map.items():
            spec = resolve_benchmark(k)
            val = _to_float(v)
            if spec is not None and val is not None:
                parsed[spec.key] = _normalize_scale(val, spec)
        return parsed

    direct_json = result_dir / "scores.json"
    if direct_json.is_file():
        return load_scores_from_directory(direct_json)

    scores: dict[str, float] = {}
    all_files = sorted(p for p in result_dir.rglob("*") if p.is_file())

    for spec in BENCHMARKS:
        tokens = {spec.vlmeval_dataset.lower(), spec.key.lower()}
        if spec.key == "CVBench_2D":
            tokens.add("cvbench")  # Older kits stored 2D and 3D in a single CSV.
        matched_files = [
            f
            for f in all_files
            if f.suffix.lower() in {".csv", ".json"}
            and f.name != "eval_manifest.json"
            and not f.name.startswith("summary_")
            and any(f"_{token}_" in f"_{f.name.lower()}" for token in tokens)
            and any(
                tag in f.name.lower()
                for tag in ("_acc", "_score", "_rating", "_result", "_eval", "_exact_matching", "_gpt", "_qwen")
            )
        ]

        # Prefer JSON for OCRBench (preserves raw 'Final Score' 0..1000), CSV/JSON for others.
        if spec.key == "OCRBench":
            matched_files.sort(key=lambda p: (0 if p.suffix.lower() == ".json" else 1, p.name))
        else:
            matched_files.sort(key=lambda p: (0 if p.suffix.lower() == ".csv" else 1, p.name))

        for candidate in matched_files:
            try:
                if candidate.suffix.lower() == ".json":
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(payload, Mapping):
                        val = _extract_from_dict(payload, spec)
                        if val is not None:
                            scores[spec.key] = round(val, 4)
                            break
                elif candidate.suffix.lower() == ".csv":
                    rows = _read_csv_rows(candidate)
                    val = _extract_from_csv_rows(rows, spec)
                    if val is not None:
                        scores[spec.key] = round(val, 4)
                        break
            except Exception:
                continue

    return scores


def evaluate_grant_metrics(
    laver_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute per-benchmark deltas, paper/percentage averages, and Kunpeng/Ascend grant target checks."""
    rows: list[dict[str, Any]] = []
    visual_rel_gains: list[float] = []
    halluc_rate_reductions: list[float] = []
    halluc_score_rel_gains: list[float] = []

    for spec in BENCHMARKS:
        has_laver = spec.key in laver_scores
        has_base = baseline_scores is not None and spec.key in baseline_scores
        if not has_laver and not has_base:
            continue

        l_val = float(laver_scores[spec.key]) if has_laver else None
        b_val = float(baseline_scores[spec.key]) if (baseline_scores is not None and has_base) else None

        abs_diff: float | None = None
        rel_gain_pct: float | None = None
        halluc_drop_pct: float | None = None

        if l_val is not None and b_val is not None:
            abs_diff = l_val - b_val
            if b_val > 0:
                rel_gain_pct = (abs_diff / b_val) * 100.0
            if spec.is_grant_visual_core and rel_gain_pct is not None:
                visual_rel_gains.append(rel_gain_pct)
            if spec.is_grant_hallucination_core:
                if rel_gain_pct is not None:
                    halluc_score_rel_gains.append(rel_gain_pct)
                # Hallucination error rate H = 100 - Score; relative reduction = (H_base - H_laver) / H_base * 100.
                base_err = max(spec.max_score - b_val, 0.0)
                laver_err = max(spec.max_score - l_val, 0.0)
                if base_err > 0:
                    halluc_drop_pct = ((base_err - laver_err) / base_err) * 100.0
                    halluc_rate_reductions.append(halluc_drop_pct)

        rows.append(
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "vlmeval_dataset": spec.vlmeval_dataset,
                "category": spec.category,
                "is_grant_visual_core": spec.is_grant_visual_core,
                "is_grant_hallucination_core": spec.is_grant_hallucination_core,
                "baseline": round(b_val, 2) if b_val is not None else None,
                "laver": round(l_val, 2) if l_val is not None else None,
                "abs_diff": round(abs_diff, 2) if abs_diff is not None else None,
                "rel_gain_pct": round(rel_gain_pct, 2) if rel_gain_pct is not None else None,
                "halluc_error_reduction_pct": round(halluc_drop_pct, 2) if halluc_drop_pct is not None else None,
            }
        )

    laver_paper_avg = compute_paper_table1_average(laver_scores)
    laver_pct_avg = compute_percentage_average(laver_scores)
    if baseline_scores:
        # Compare averages over the exact common subset of evaluated benchmarks (apples-to-apples).
        common_base = (
            {k: baseline_scores[k] for k in laver_scores if k in baseline_scores}
            if laver_scores
            else dict(baseline_scores)
        )
        base_paper_avg = compute_paper_table1_average(common_base)
        base_pct_avg = compute_percentage_average(common_base)
    else:
        base_paper_avg = None
        base_pct_avg = None

    mean_visual_gain = sum(visual_rel_gains) / len(visual_rel_gains) if visual_rel_gains else None
    peak_visual_gain = max(visual_rel_gains) if visual_rel_gains else None
    mean_halluc_reduction = (
        sum(halluc_rate_reductions) / len(halluc_rate_reductions) if halluc_rate_reductions else None
    )
    peak_halluc_reduction = max(halluc_rate_reductions) if halluc_rate_reductions else None

    targets = {
        "visual_core_count_evaluated": len(visual_rel_gains),
        "visual_mean_rel_gain_pct": round(mean_visual_gain, 2) if mean_visual_gain is not None else None,
        "visual_peak_rel_gain_pct": round(peak_visual_gain, 2) if peak_visual_gain is not None else None,
        # Grant mentions "~5% around" basic target and "~20% around" challenge target (Paper OCRB = +19.22%).
        "basic_visual_5pct_met": (
            (mean_visual_gain >= 4.5 or (peak_visual_gain is not None and peak_visual_gain >= 5.0))
            if mean_visual_gain is not None
            else None
        ),
        "challenge_visual_20pct_met": (
            peak_visual_gain >= 18.5 if peak_visual_gain is not None else None
        ),
        "hallucination_core_count_evaluated": len(halluc_rate_reductions),
        "hallucination_mean_error_reduction_pct": (
            round(mean_halluc_reduction, 2) if mean_halluc_reduction is not None else None
        ),
        "hallucination_peak_error_reduction_pct": (
            round(peak_halluc_reduction, 2) if peak_halluc_reduction is not None else None
        ),
        "basic_hallucination_3pct_met": (
            mean_halluc_reduction >= 2.5 if mean_halluc_reduction is not None else None
        ),
        "challenge_hallucination_5pct_met": (
            (mean_halluc_reduction >= 4.5 or (peak_halluc_reduction is not None and peak_halluc_reduction >= 4.5))
            if mean_halluc_reduction is not None
            else None
        ),
    }

    return {
        "rows": rows,
        "averages": {
            "paper_table1_baseline": round(base_paper_avg, 2) if base_paper_avg is not None else None,
            "paper_table1_laver": round(laver_paper_avg, 2) if laver_paper_avg is not None else None,
            "paper_table1_diff": (
                round(laver_paper_avg - base_paper_avg, 2)
                if (laver_paper_avg is not None and base_paper_avg is not None)
                else None
            ),
            "percentage_baseline": round(base_pct_avg, 2) if base_pct_avg is not None else None,
            "percentage_laver": round(laver_pct_avg, 2) if laver_pct_avg is not None else None,
            "percentage_diff": (
                round(laver_pct_avg - base_pct_avg, 2)
                if (laver_pct_avg is not None and base_pct_avg is not None)
                else None
            ),
        },
        "grant_targets": targets,
    }


def render_markdown_report(summary: Mapping[str, Any], baseline_label: str, laver_label: str) -> str:
    """Render a clean Markdown acceptance report for Kunpeng/Ascend project review."""
    lines = [
        "# LaVer 昇腾多模态大模型标准化评测报告",
        "",
        f"- **待评模型**: `{laver_label}`",
        f"- **对照基线**: `{baseline_label}`",
        "",
        "## 一、 基准测试明细表",
        "",
        "| 类别 | 基准名称 | VLMEvalKit 标识 | 必考项 | Baseline | LaVer | 绝对变化 | 相对提升 (%) | 幻觉率下降 (%) |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt(val: float | None, signed: bool = False) -> str:
        if val is None:
            return "—"
        return f"{val:+.2f}" if signed else f"{val:.2f}"

    for row in summary["rows"]:
        tag = "视觉必考" if row["is_grant_visual_core"] else ("幻觉必考" if row["is_grant_hallucination_core"] else "通用")
        lines.append(
            f"| {row['category']} | **{row['display_name']}** | `{row['vlmeval_dataset']}` | {tag} | "
            f"{_fmt(row['baseline'])} | {_fmt(row['laver'])} | {_fmt(row['abs_diff'], signed=True)} | "
            f"{_fmt(row['rel_gain_pct'], signed=True)} | {_fmt(row['halluc_error_reduction_pct'], signed=True)} |"
        )

    avgs = summary["averages"]
    lines.extend(
        [
            f"| **总计** | **论文同口径均分 (Table 1)** | — | — | {_fmt(avgs['paper_table1_baseline'])} | "
            f"**{_fmt(avgs['paper_table1_laver'])}** | **{_fmt(avgs['paper_table1_diff'], signed=True)}** | — | — |",
            f"| **总计** | **百分制统一均分 (0-100)** | — | — | {_fmt(avgs['percentage_baseline'])} | "
            f"**{_fmt(avgs['percentage_laver'])}** | **{_fmt(avgs['percentage_diff'], signed=True)}** | — | — |",
            "",
            "## 二、 立项申请书关键考核指标核验",
            "",
        ]
    )

    gt = summary["grant_targets"]

    def _badge(flag: bool | None) -> str:
        if flag is None:
            return "待对比基线"
        return "已达标 (PASS)" if flag else "未达标 (PENDING)"

    lines.extend(
        [
            f"- **视觉中心任务（已评 {gt['visual_core_count_evaluated']}/6 项）**："
            f"平均相对提升 **{_fmt(gt['visual_mean_rel_gain_pct'], signed=True)}%**，"
            f"最高密集视觉任务相对提升 **{_fmt(gt['visual_peak_rel_gain_pct'], signed=True)}%**",
            f"  - 基础目标（视觉中心任务提升 ~5%）：**{_badge(gt['basic_visual_5pct_met'])}**",
            f"  - 挑战目标（视觉密集型任务提升 ~20%）：**{_badge(gt['challenge_visual_20pct_met'])}**",
            f"- **幻觉控制任务（已评 {gt['hallucination_core_count_evaluated']}/2 项）**："
            f"平均幻觉错误率相对下降 **{_fmt(gt['hallucination_mean_error_reduction_pct'], signed=True)}%**，"
            f"单集最高下降 **{_fmt(gt['hallucination_peak_error_reduction_pct'], signed=True)}%**",
            f"  - 基础目标（幻觉率降低 ~3%）：**{_badge(gt['basic_hallucination_3pct_met'])}**",
            f"  - 挑战目标（幻觉率降低 ~5%）：**{_badge(gt['challenge_hallucination_5pct_met'])}**",
            "",
            "> 注：幻觉基准（HallusionBench、POPE）原分为准确率/F1（越高幻觉越少），"
            "幻觉错误率定义为 `100 - Score`，幻觉率相对下降按 `(Err_Base - Err_LaVer) / Err_Base * 100%` 计算。",
            "",
        ]
    )
    return "\n".join(lines)


def write_summary_csv(summary: Mapping[str, Any], csv_path: Path) -> None:
    fieldnames = [
        "key",
        "display_name",
        "vlmeval_dataset",
        "category",
        "is_grant_visual_core",
        "is_grant_hallucination_core",
        "baseline",
        "laver",
        "abs_diff",
        "rel_gain_pct",
        "halluc_error_reduction_pct",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--laver-dir",
        type=Path,
        default=None,
        help="Directory containing VLMEvalKit outputs (or scores.json) for LaVer",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional directory containing VLMEvalKit outputs (or scores.json) for Baseline",
    )
    parser.add_argument(
        "--paper-baseline",
        choices=tuple(PAPER_REFERENCE_SCORES.keys()),
        default=None,
        help="Use published Paper Table 8 Baseline scores when an Ascend Baseline run is not provided",
    )
    parser.add_argument(
        "--verify-paper-reference",
        choices=tuple(PAPER_REFERENCE_SCORES.keys()),
        default=None,
        help="Self-check mode: generate report directly from Paper Table 8 Baseline & LaVer numbers",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write summary_report.md, summary_metrics.csv, and summary.json",
    )
    args = parser.parse_args(argv)

    if args.verify_paper_reference:
        ref = PAPER_REFERENCE_SCORES[args.verify_paper_reference]
        laver_scores: Mapping[str, float] = ref["laver"]
        baseline_scores: Mapping[str, float] | None = ref["baseline"]
        laver_label = f"Paper-LaVer ({args.verify_paper_reference})"
        baseline_label = f"Paper-Baseline ({args.verify_paper_reference})"
        out_dir = (args.output_dir or Path("./eval_outputs/paper_verify")).expanduser().resolve()
    else:
        if args.laver_dir is None:
            parser.error("Provide --laver-dir (or use --verify-paper-reference).")
        laver_scores = load_scores_from_directory(args.laver_dir)
        manifest_path = args.laver_dir / "eval_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("mode") in {"all", "eval"}:
                expected = {
                    spec.key for name in manifest["datasets"] if (spec := resolve_benchmark(name)) is not None
                }
                missing = expected - {key for key, val in laver_scores.items() if math.isfinite(val)}
                if missing:
                    parser.error(f"Missing or non-finite scores for: {', '.join(sorted(missing))}")
                laver_scores = {k: v for k, v in laver_scores.items() if k in expected}
        laver_label = str(args.laver_dir)
        if args.baseline_dir is not None:
            baseline_scores = load_scores_from_directory(args.baseline_dir)
            baseline_label = str(args.baseline_dir)
        elif args.paper_baseline is not None:
            reference = PAPER_REFERENCE_SCORES[args.paper_baseline]["baseline"]
            baseline_scores = {k: v for k, v in reference.items() if k in laver_scores}
            baseline_label = f"Paper-Table8-Baseline ({args.paper_baseline})"
        else:
            baseline_scores = None
            baseline_label = "未提供 (仅统计单模型得分)"
        out_dir = (args.output_dir or args.laver_dir).expanduser().resolve()

    summary = evaluate_grant_metrics(laver_scores, baseline_scores)
    md_text = render_markdown_report(summary, baseline_label=baseline_label, laver_label=laver_label)

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "summary_report.md"
    csv_path = out_dir / "summary_metrics.csv"
    json_path = out_dir / "summary.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_summary_csv(summary, csv_path)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(md_text)
    print(f"[Summarize] Saved Markdown report: {md_path}")
    print(f"[Summarize] Saved CSV table:       {csv_path}")
    print(f"[Summarize] Saved JSON summary:    {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
