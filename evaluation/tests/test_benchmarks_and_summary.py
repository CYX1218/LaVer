"""Unit tests for benchmark alias mapping, Paper Table 1/8 score reproduction, and VLMEvalKit output parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from laver_eval.benchmarks import (
    PAPER_REFERENCE_SCORES,
    resolve_benchmark,
    resolve_max_new_tokens,
    resolve_suite_or_datasets,
)
from summarize_results import evaluate_grant_metrics, load_scores_from_directory, main as summarize_main


def test_grant_proposal_aliases_resolve_cleanly() -> None:
    assert resolve_benchmark("ChatVQA").vlmeval_dataset == "ChartQA_TEST"
    assert resolve_benchmark("HulluBench").vlmeval_dataset == "HallusionBench"
    assert resolve_benchmark("CV-Bench").vlmeval_dataset == "CV-Bench-2D"
    assert resolve_benchmark("CV-Bench-2D").key == "CVBench_2D"
    assert resolve_benchmark("OCRB").vlmeval_dataset == "OCRBench"

    core8 = resolve_suite_or_datasets("grant_core8")
    assert len(core8) == 8
    assert "ChartQA_TEST" in core8
    assert "HallusionBench" in core8
    assert "CV-Bench-2D" in core8

    full17 = resolve_suite_or_datasets("paper_full17")
    assert len(full17) == 17


def test_cvbench_2d_uses_source_average(tmp_path: Path) -> None:
    (tmp_path / "trial_CV-Bench-2D_acc.csv").write_text(
        "split,ADE20K,COCO,Overall\n2D,0.0,0.5,0.25\n", encoding="utf-8"
    )
    assert load_scores_from_directory(tmp_path) == {"CVBench_2D": 25.0}
    assert resolve_suite_or_datasets(datasets=["CVBench", "CV-Bench-2D"]) == ["CV-Bench-2D"]


def test_summary_checks_manifest_and_excludes_unrequested_scores(tmp_path: Path) -> None:
    (tmp_path / "eval_manifest.json").write_text(
        json.dumps({"mode": "all", "datasets": ["CV-Bench-2D", "POPE"]}), encoding="utf-8"
    )
    (tmp_path / "trial_CV-Bench-2D_acc.csv").write_text("split,Overall\n2D,0.25\n", encoding="utf-8")
    (tmp_path / "trial_MMVP_acc.csv").write_text("Average,Overall\n0.5,0.1\n", encoding="utf-8")
    args = ["--laver-dir", str(tmp_path), "--paper-baseline", "siglip2_qwen2_5_7b"]
    with pytest.raises(SystemExit, match="2"):
        summarize_main(args)
    pope = tmp_path / "trial_POPE_score.csv"
    pope.write_text("split,Overall\nOverall,nan\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        summarize_main(args)
    pope.write_text("split,Overall\nOverall,0\n", encoding="utf-8")
    assert summarize_main(args) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {r["key"]: r["laver"] for r in summary["rows"]} == {"CVBench_2D": 25.0, "POPE": 0.0}


def test_max_new_tokens_budget_resolution() -> None:
    assert resolve_max_new_tokens("OCRBench", default_max_new_tokens=512) == 512
    assert resolve_max_new_tokens("POPE", default_max_new_tokens=256) >= 64
    # Explicit tiny smoke cap (<64) is respected
    assert resolve_max_new_tokens("OCRBench", default_max_new_tokens=16) == 16


def test_exact_paper_table8_average_and_grant_targets_reproduction() -> None:
    siglip = PAPER_REFERENCE_SCORES["siglip2_qwen2_5_7b"]
    summary_siglip = evaluate_grant_metrics(siglip["laver"], siglip["baseline"])
    avgs = summary_siglip["averages"]
    assert avgs["paper_table1_baseline"] == 55.72
    assert avgs["paper_table1_laver"] == 57.87
    assert avgs["paper_table1_diff"] == 2.15

    ocr_row = next(r for r in summary_siglip["rows"] if r["key"] == "OCRBench")
    assert ocr_row["rel_gain_pct"] == 19.22

    gt = summary_siglip["grant_targets"]
    assert gt["basic_visual_5pct_met"] is True
    assert gt["challenge_visual_20pct_met"] is True
    assert gt["basic_hallucination_3pct_met"] is True
    assert gt["challenge_hallucination_5pct_met"] is True

    clip = PAPER_REFERENCE_SCORES["clip_qwen2_5_7b"]
    summary_clip = evaluate_grant_metrics(clip["laver"], clip["baseline"])
    assert summary_clip["averages"]["paper_table1_baseline"] == 50.58
    assert summary_clip["averages"]["paper_table1_laver"] == 53.24

    # Partial suite (e.g. only 2 benchmarks run) compares baseline average on the exact same 2 benchmarks
    partial_laver = {"POPE": 91.23, "MMVP": 70.33}
    summary_partial = evaluate_grant_metrics(partial_laver, siglip["baseline"])
    assert summary_partial["averages"]["percentage_baseline"] == round((90.90 + 69.00) / 2, 2)
    assert summary_partial["averages"]["percentage_laver"] == round((91.23 + 70.33) / 2, 2)


def test_vlmevalkit_score_file_formats_parsing_and_cli(tmp_path: Path) -> None:
    model_dir = tmp_path / "LaVer_Ascend_7B"
    model_dir.mkdir()

    # 1. OCRBench JSON with both raw Final Score (639) and normalized (63.9)
    (model_dir / "LaVer_Ascend_7B_OCRBench_score.json").write_text(
        json.dumps({"Text Recognition": 210, "Final Score": 639, "Final Score Norm": 63.9}),
        encoding="utf-8",
    )
    # 2. MME CSV with perception + cognition columns
    (model_dir / "LaVer_Ascend_7B_MME_score.csv").write_text(
        "perception,cognition\n1200.50,312.00\n",
        encoding="utf-8",
    )
    # 3. CVBench CSV with 2D / 3D / Overall rows in 0..1 ratio format
    (model_dir / "LaVer_Ascend_7B_CVBench_acc.csv").write_text(
        "split,acc\n2D,0.6982\n3D,0.5500\nOverall,0.6241\n",
        encoding="utf-8",
    )
    # 4. POPE CSV with split rows
    (model_dir / "LaVer_Ascend_7B_POPE_score.csv").write_text(
        "split,Overall,acc,f1\nrandom,92.00,91.80,92.00\nOverall,91.23,91.10,91.23\n",
        encoding="utf-8",
    )
    # 5. HallusionBench CSV with aAcc
    (model_dir / "LaVer_Ascend_7B_HallusionBench_score.csv").write_text(
        "split,aAcc,fAcc,qAcc\nOverall,58.04,41.20,38.90\n",
        encoding="utf-8",
    )
    # 6. ChartQA CSV in 0..1 ratio
    (model_dir / "LaVer_Ascend_7B_ChartQA_TEST_acc.csv").write_text(
        "Overall\n0.5024\n",
        encoding="utf-8",
    )

    scores = load_scores_from_directory(model_dir)
    assert scores["OCRBench"] == 639.0
    assert scores["MME"] == 1512.5
    assert scores["CVBench_2D"] == 69.82
    assert scores["POPE"] == 91.23
    assert scores["HallusionBench"] == 58.04
    assert scores["ChartQA"] == 50.24

    rc = summarize_main(
        [
            "--laver-dir",
            str(model_dir),
            "--paper-baseline",
            "siglip2_qwen2_5_7b",
            "--output-dir",
            str(tmp_path / "report_out"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "report_out" / "summary_report.md").is_file()
    assert (tmp_path / "report_out" / "summary_metrics.csv").is_file()
    assert (tmp_path / "report_out" / "summary.json").is_file()
