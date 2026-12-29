"""Benchmark registry, dataset alias mapping, suites, and paper reference scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata and scoring specification for one multimodal benchmark."""

    key: str
    vlmeval_dataset: str
    display_name: str
    category: str  # general | ocr | vision_centric | math_know | hallucination
    aliases: tuple[str, ...]
    max_score: float = 100.0
    paper_norm_divisor: float = 1.0  # Divisors used in LaVer Paper Table 1/8 Average
    recommended_max_new_tokens: int = 256
    is_grant_visual_core: bool = False
    is_grant_hallucination_core: bool = False
    submetric_hint: str | None = None


# Ordered identically to LaVer Paper Table 8 / Table 12 (all 17 benchmarks).
# Note on paper_norm_divisor:
# Paper Sec 5.1 states: "Average scores are computed across all benchmarks, with MME and OCRB
# normalized to [0.0, 1.0]." Verified against Table 8 (SigLIP2-7B: 55.72 -> 57.87; CLIP-7B:
# 50.58 -> 53.24): percentage benchmarks remain on [0, 100], OCRBench is divided by 1000.0,
# and MME is divided by 2400.0 (while standard 0-100 normalization uses MME / 28.0 and OCRB / 10.0).
BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        key="GQA",
        vlmeval_dataset="GQA_TestDev_Balanced",
        display_name="GQA",
        category="general",
        aliases=("gqa", "gqa_testdev_balanced", "gqa_testdev"),
        recommended_max_new_tokens=64,
    ),
    BenchmarkSpec(
        key="MMBench_EN",
        vlmeval_dataset="MMBench_DEV_EN",
        display_name="MMBench-EN",
        category="general",
        aliases=("mmbench", "mmbench_en", "mmbench_dev_en", "mmben", "mmb"),
        recommended_max_new_tokens=64,
    ),
    BenchmarkSpec(
        key="SEED_Image",
        vlmeval_dataset="SEEDBench_IMG",
        display_name="SEED-Image",
        category="general",
        aliases=("seed", "seed_i", "seed_image", "seedbench_img", "seedbench"),
        recommended_max_new_tokens=64,
    ),
    BenchmarkSpec(
        key="MME",
        vlmeval_dataset="MME",
        display_name="MME",
        category="general",
        aliases=("mme",),
        max_score=2800.0,
        paper_norm_divisor=2400.0,
        recommended_max_new_tokens=64,
    ),
    BenchmarkSpec(
        key="RealWorldQA",
        vlmeval_dataset="RealWorldQA",
        display_name="RealWorldQA",
        category="general",
        aliases=("realworldqa", "rwqa"),
        recommended_max_new_tokens=128,
    ),
    BenchmarkSpec(
        key="MMMU",
        vlmeval_dataset="MMMU_DEV_VAL",
        display_name="MMMU",
        category="general",
        aliases=("mmmu", "mmmu_dev_val", "mmmu_val"),
        recommended_max_new_tokens=512,
    ),
    BenchmarkSpec(
        key="MMStar",
        vlmeval_dataset="MMStar",
        display_name="MMStar",
        category="general",
        aliases=("mmstar", "mm*"),
        recommended_max_new_tokens=128,
    ),
    BenchmarkSpec(
        key="OCRBench",
        vlmeval_dataset="OCRBench",
        display_name="OCR-Bench",
        category="ocr",
        aliases=("ocrbench", "ocr-bench", "ocrb"),
        max_score=1000.0,
        paper_norm_divisor=1000.0,
        recommended_max_new_tokens=512,
        is_grant_visual_core=True,
    ),
    BenchmarkSpec(
        key="TextVQA",
        vlmeval_dataset="TextVQA_VAL",
        display_name="TextVQA",
        category="ocr",
        aliases=("textvqa", "textvqa_val", "tvqa"),
        recommended_max_new_tokens=256,
        is_grant_visual_core=True,
    ),
    BenchmarkSpec(
        key="ChartQA",
        vlmeval_dataset="ChartQA_TEST",
        display_name="ChartQA",
        category="ocr",
        # Includes 'chatvqa' alias to handle the spelling in the grant proposal.
        aliases=("chartqa", "chartqa_test", "cqa", "chatvqa"),
        recommended_max_new_tokens=512,
        is_grant_visual_core=True,
    ),
    BenchmarkSpec(
        key="AI2D",
        vlmeval_dataset="AI2D_TEST",
        display_name="AI2D",
        category="ocr",
        aliases=("ai2d", "ai2d_test"),
        recommended_max_new_tokens=128,
        is_grant_visual_core=True,
    ),
    BenchmarkSpec(
        key="MMVP",
        vlmeval_dataset="MMVP",
        display_name="MMVP",
        category="vision_centric",
        aliases=("mmvp",),
        recommended_max_new_tokens=128,
        is_grant_visual_core=True,
    ),
    BenchmarkSpec(
        key="CVBench_2D",
        vlmeval_dataset="CV-Bench-2D",
        display_name="CV-Bench-2D",
        category="vision_centric",
        aliases=("cvbench", "cvbench_2d", "cv-bench", "cv-bench-2d", "cv-b2d"),
        recommended_max_new_tokens=128,
        is_grant_visual_core=True,
        submetric_hint="2D",
    ),
    BenchmarkSpec(
        key="ScienceQA",
        vlmeval_dataset="ScienceQA_TEST",
        display_name="ScienceQA",
        category="math_know",
        aliases=("scienceqa", "scienceqa_test", "sqa"),
        recommended_max_new_tokens=256,
    ),
    BenchmarkSpec(
        key="MathVista",
        vlmeval_dataset="MathVista_MINI",
        display_name="MathVista",
        category="math_know",
        aliases=("mathvista", "mathvista_mini", "mathv"),
        recommended_max_new_tokens=512,
    ),
    BenchmarkSpec(
        key="HallusionBench",
        vlmeval_dataset="HallusionBench",
        display_name="HallusionBench",
        category="hallucination",
        # Includes 'hullubench' alias to handle the spelling in the grant proposal.
        aliases=("hallusionbench", "hallucinationbench", "hullubench", "hallu"),
        recommended_max_new_tokens=256,
        is_grant_hallucination_core=True,
        submetric_hint="aAcc",
    ),
    BenchmarkSpec(
        key="POPE",
        vlmeval_dataset="POPE",
        display_name="POPE",
        category="hallucination",
        aliases=("pope",),
        recommended_max_new_tokens=64,
        is_grant_hallucination_core=True,
        submetric_hint="Overall",
    ),
)

BENCHMARK_BY_KEY: dict[str, BenchmarkSpec] = {spec.key: spec for spec in BENCHMARKS}

_ALIAS_MAP: dict[str, BenchmarkSpec] = {}
for _spec in BENCHMARKS:
    _ALIAS_MAP[_spec.key.lower()] = _spec
    _ALIAS_MAP[_spec.vlmeval_dataset.lower()] = _spec
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias.lower()] = _spec


BENCHMARK_SUITES: dict[str, tuple[str, ...]] = {
    # Fast 4-benchmark sanity suite covering hallucination, OCR, chart, and vision-centric VQA.
    "smoke4": ("POPE", "OCRBench", "ChartQA", "MMVP"),
    # Exact 8 mandatory benchmarks specified in the Kunpeng/Ascend grant proposal.
    "grant_core8": (
        "CVBench_2D",
        "MMVP",
        "OCRBench",
        "TextVQA",
        "ChartQA",
        "AI2D",
        "HallusionBench",
        "POPE",
    ),
    # Full 17-benchmark evaluation suite from LaVer CVPR 2026 Paper Table 1 / Table 8.
    "paper_full17": tuple(spec.key for spec in BENCHMARKS),
}


# Reference numbers from LaVer Paper Table 8 / Table 12 (Qwen2.5-7B-Instruct backbone).
PAPER_REFERENCE_SCORES: dict[str, dict[str, dict[str, float]]] = {
    "siglip2_qwen2_5_7b": {
        "baseline": {
            "GQA": 55.03,
            "MMBench_EN": 73.97,
            "SEED_Image": 67.57,
            "MME": 1510.73,
            "RealWorldQA": 53.86,
            "MMMU": 44.78,
            "MMStar": 49.06,
            "OCRBench": 536.00,
            "TextVQA": 62.06,
            "ChartQA": 43.52,
            "AI2D": 73.74,
            "MMVP": 69.00,
            "CVBench_2D": 67.87,
            "ScienceQA": 86.51,
            "MathVista": 52.20,
            "HallusionBench": 56.05,
            "POPE": 90.90,
        },
        "laver": {
            "GQA": 56.78,
            "MMBench_EN": 75.60,
            "SEED_Image": 68.62,
            "MME": 1512.50,
            "RealWorldQA": 59.35,
            "MMMU": 46.33,
            "MMStar": 52.01,
            "OCRBench": 639.00,
            "TextVQA": 63.93,
            "ChartQA": 50.24,
            "AI2D": 75.55,
            "MMVP": 70.33,
            "CVBench_2D": 69.82,
            "ScienceQA": 89.09,
            "MathVista": 55.60,
            "HallusionBench": 58.04,
            "POPE": 91.23,
        },
    },
    "clip_qwen2_5_7b": {
        "baseline": {
            "GQA": 51.51,
            "MMBench_EN": 68.64,
            "SEED_Image": 64.36,
            "MME": 1289.62,
            "RealWorldQA": 54.25,
            "MMMU": 44.56,
            "MMStar": 43.17,
            "OCRBench": 306.00,
            "TextVQA": 43.86,
            "ChartQA": 27.36,
            "AI2D": 66.00,
            "MMVP": 60.00,
            "CVBench_2D": 64.39,
            "ScienceQA": 81.61,
            "MathVista": 45.40,
            "HallusionBench": 53.42,
            "POPE": 90.50,
        },
        "laver": {
            "GQA": 54.77,
            "MMBench_EN": 69.93,
            "SEED_Image": 65.20,
            "MME": 1474.65,
            "RealWorldQA": 56.47,
            "MMMU": 44.56,
            "MMStar": 45.45,
            "OCRBench": 365.00,
            "TextVQA": 49.93,
            "ChartQA": 39.36,
            "AI2D": 70.40,
            "MMVP": 64.00,
            "CVBench_2D": 65.58,
            "ScienceQA": 83.30,
            "MathVista": 48.90,
            "HallusionBench": 55.95,
            "POPE": 90.30,
        },
    },
}


def resolve_benchmark(name: str) -> BenchmarkSpec | None:
    """Resolve any benchmark key, VLMEvalKit dataset name, or proposal alias to a BenchmarkSpec."""
    cleaned = name.strip().lower()
    return _ALIAS_MAP.get(cleaned)


def resolve_suite_or_datasets(
    suite: str | None = None,
    datasets: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return deduplicated VLMEvalKit dataset names from a preset suite and/or explicit list."""
    selected: list[str] = []
    seen: set[str] = set()

    if suite:
        if suite not in BENCHMARK_SUITES:
            valid = ", ".join(sorted(BENCHMARK_SUITES))
            raise ValueError(f"Unknown benchmark suite {suite!r}. Available suites: {valid}")
        for key in BENCHMARK_SUITES[suite]:
            ds_name = BENCHMARK_BY_KEY[key].vlmeval_dataset
            if ds_name not in seen:
                seen.add(ds_name)
                selected.append(ds_name)

    if datasets:
        for item in datasets:
            spec = resolve_benchmark(item)
            ds_name = spec.vlmeval_dataset if spec is not None else item.strip()
            if ds_name and ds_name not in seen:
                seen.add(ds_name)
                selected.append(ds_name)

    if not selected:
        raise ValueError("Specify at least one benchmark via --suite or --data.")
    return selected


def resolve_max_new_tokens(dataset_name: str | None, default_max_new_tokens: int = 512) -> int:
    """Choose an appropriate generation budget for a dataset while respecting user floor/override."""
    if not dataset_name:
        return default_max_new_tokens
    spec = resolve_benchmark(dataset_name)
    if spec is None:
        return default_max_new_tokens
    # Never go below user-configured max_new_tokens if user explicitly set a small cap,
    # otherwise use at least the benchmark's recommended token budget when default >= 256.
    if default_max_new_tokens < 64:
        return default_max_new_tokens
    return max(spec.recommended_max_new_tokens, min(default_max_new_tokens, 512))


def compute_paper_table1_average(scores: Mapping[str, float]) -> float | None:
    """Compute the exact Paper Table 1 / Table 8 normalized average across available benchmarks."""
    values: list[float] = []
    for spec in BENCHMARKS:
        if spec.key not in scores:
            continue
        raw = float(scores[spec.key])
        values.append(raw / spec.paper_norm_divisor)
    if not values:
        return None
    return sum(values) / len(values)


def compute_percentage_average(scores: Mapping[str, float]) -> float | None:
    """Compute standard [0, 100] percentage-scaled average across available benchmarks."""
    values: list[float] = []
    for spec in BENCHMARKS:
        if spec.key not in scores:
            continue
        raw = float(scores[spec.key])
        values.append((raw / spec.max_score) * 100.0)
    if not values:
        return None
    return sum(values) / len(values)
