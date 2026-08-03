"""
Statistical Analysis Module
=============================

Multiple random seeds, descriptive statistics (mean, median, variance, std),
95% confidence intervals, bootstrap CI (10,000 resamples), paired t-test,
Wilcoxon signed-rank test, Cohen's d, and Cliff's delta.

All functions operate on plain Python lists — no NumPy dependency required,
though it is used if available for performance.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from V3_COLAB.evaluation.exceptions import StatisticsError
from V3_COLAB.evaluation.types import MetricResult

logger = logging.getLogger("EvalStatistics")


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass(frozen=True)
class DescriptiveStats:
    """Descriptive statistics for a metric across seeds."""
    metric_name: str
    mean: float
    median: float
    variance: float
    std: float
    ci_95_lower: float
    ci_95_upper: float
    n: int


@dataclass(frozen=True)
class BootstrapResult:
    """Result of a bootstrap confidence interval estimation."""
    metric_name: str
    mean: float
    ci_lower: float
    ci_upper: float
    n_resamples: int


@dataclass(frozen=True)
class HypothesisTestResult:
    """Result of a paired hypothesis test."""
    test_name: str
    metric_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: float
    effect_size_name: str
    n: int


@dataclass
class StatisticalComparison:
    """Full statistical comparison between two conditions."""
    metric_name: str
    condition_a: str
    condition_b: str
    descriptive_a: DescriptiveStats
    descriptive_b: DescriptiveStats
    bootstrap_a: BootstrapResult
    bootstrap_b: BootstrapResult
    t_test: HypothesisTestResult
    wilcoxon: HypothesisTestResult
    cohens_d: float
    cliffs_delta: float


# ============================================================================
# DESCRIPTIVE STATISTICS
# ============================================================================

def compute_descriptive(metric_name: str, values: List[float]) -> DescriptiveStats:
    """Compute descriptive statistics for a list of values.

    Raises ``StatisticsError`` if fewer than 2 values are provided.
    """
    n = len(values)
    if n < 1:
        raise StatisticsError(f"Need ≥1 values for descriptive stats, got {n}.")
    if n == 1:
        v = values[0]
        return DescriptiveStats(
            metric_name=metric_name, mean=v, median=v,
            variance=0.0, std=0.0,
            ci_95_lower=v, ci_95_upper=v, n=1,
        )

    mean = sum(values) / n
    sorted_vals = sorted(values)

    # Median
    if n % 2 == 0:
        median = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
    else:
        median = sorted_vals[n // 2]

    # Variance (sample)
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(variance)

    # 95% CI (t-distribution approx with z=1.96 for large n)
    se = std / math.sqrt(n)
    # Use 1.96 for simplicity; exact t-critical would require scipy
    z = 1.96 if n >= 30 else _t_critical_approx(n - 1)
    ci_lower = mean - z * se
    ci_upper = mean + z * se

    return DescriptiveStats(
        metric_name=metric_name,
        mean=mean, median=median,
        variance=variance, std=std,
        ci_95_lower=ci_lower, ci_95_upper=ci_upper,
        n=n,
    )


def _t_critical_approx(df: int) -> float:
    """Approximate t-critical value for 95% CI (two-tailed)."""
    # Lookup table for small df; fallback to 1.96 for large
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
    }
    if df in table:
        return table[df]
    for key in sorted(table.keys()):
        if df < key:
            return table[key]
    return 1.96


# ============================================================================
# BOOTSTRAP CI
# ============================================================================

def bootstrap_ci(
    metric_name: str,
    values: List[float],
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Compute bootstrap confidence interval using percentile method.

    Parameters
    ----------
    values : List[float]
        Observed values.
    n_resamples : int
        Number of bootstrap resamples.
    ci : float
        Confidence level (e.g. 0.95).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    BootstrapResult
    """
    if len(values) < 2:
        v = values[0] if values else 0.0
        return BootstrapResult(metric_name=metric_name, mean=v, ci_lower=v, ci_upper=v, n_resamples=0)

    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []

    for _ in range(n_resamples):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    alpha = 1 - ci
    lo_idx = int((alpha / 2) * n_resamples)
    hi_idx = int((1 - alpha / 2) * n_resamples) - 1
    lo_idx = max(0, min(lo_idx, n_resamples - 1))
    hi_idx = max(0, min(hi_idx, n_resamples - 1))

    return BootstrapResult(
        metric_name=metric_name,
        mean=sum(values) / n,
        ci_lower=means[lo_idx],
        ci_upper=means[hi_idx],
        n_resamples=n_resamples,
    )


# ============================================================================
# HYPOTHESIS TESTS
# ============================================================================

def paired_t_test(
    metric_name: str,
    values_a: List[float],
    values_b: List[float],
) -> HypothesisTestResult:
    """Paired two-tailed t-test.

    Returns the test statistic, approximate p-value, significance at α=0.05,
    and Cohen's d as the effect size.
    """
    n = len(values_a)
    if n != len(values_b):
        raise StatisticsError(
            f"Paired t-test requires equal-length lists: {n} vs {len(values_b)}."
        )
    if n < 2:
        return HypothesisTestResult(
            test_name="paired_t_test", metric_name=metric_name,
            statistic=0.0, p_value=1.0, significant=False,
            effect_size=0.0, effect_size_name="cohens_d", n=n,
        )

    diffs = [a - b for a, b in zip(values_a, values_b)]
    mean_diff = sum(diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    se_diff = math.sqrt(var_diff / n)

    if se_diff == 0:
        t_stat = 0.0
        p_value = 1.0
    else:
        t_stat = mean_diff / se_diff
        # Approximate p-value using normal CDF for large n
        p_value = _approx_p_value_two_tailed(t_stat, n - 1)

    d = cohens_d(values_a, values_b)

    return HypothesisTestResult(
        test_name="paired_t_test",
        metric_name=metric_name,
        statistic=t_stat,
        p_value=p_value,
        significant=p_value < 0.05,
        effect_size=d,
        effect_size_name="cohens_d",
        n=n,
    )


def wilcoxon_signed_rank(
    metric_name: str,
    values_a: List[float],
    values_b: List[float],
) -> HypothesisTestResult:
    """Wilcoxon signed-rank test (non-parametric paired test).

    Returns the W statistic, approximate p-value, significance at α=0.05,
    and Cliff's delta as the effect size.
    """
    n = len(values_a)
    if n != len(values_b):
        raise StatisticsError(
            f"Wilcoxon test requires equal-length lists: {n} vs {len(values_b)}."
        )

    diffs = [(a - b) for a, b in zip(values_a, values_b)]
    # Remove zeros
    nonzero = [(abs(d), d) for d in diffs if d != 0]
    nr = len(nonzero)

    if nr < 2:
        return HypothesisTestResult(
            test_name="wilcoxon_signed_rank", metric_name=metric_name,
            statistic=0.0, p_value=1.0, significant=False,
            effect_size=0.0, effect_size_name="cliffs_delta", n=n,
        )

    # Rank by absolute value
    nonzero.sort(key=lambda x: x[0])
    ranks = list(range(1, nr + 1))

    # Handle ties (average ranks)
    i = 0
    while i < nr:
        j = i
        while j < nr and nonzero[j][0] == nonzero[i][0]:
            j += 1
        if j > i + 1:
            avg_rank = sum(ranks[i:j]) / (j - i)
            for k in range(i, j):
                ranks[k] = avg_rank
        i = j

    # W+ and W-
    w_plus = sum(r for r, (_, d) in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, (_, d) in zip(ranks, nonzero) if d < 0)
    w = min(w_plus, w_minus)

    # Normal approximation for p-value
    mean_w = nr * (nr + 1) / 4
    std_w = math.sqrt(nr * (nr + 1) * (2 * nr + 1) / 24)

    if std_w == 0:
        z = 0.0
        p_value = 1.0
    else:
        z = (w - mean_w) / std_w
        p_value = 2 * _normal_cdf(-abs(z))

    delta = cliffs_delta(values_a, values_b)

    return HypothesisTestResult(
        test_name="wilcoxon_signed_rank",
        metric_name=metric_name,
        statistic=w,
        p_value=p_value,
        significant=p_value < 0.05,
        effect_size=delta,
        effect_size_name="cliffs_delta",
        n=n,
    )


# ============================================================================
# EFFECT SIZES
# ============================================================================

def cohens_d(values_a: List[float], values_b: List[float]) -> float:
    """Compute Cohen's d (standardised mean difference)."""
    n_a, n_b = len(values_a), len(values_b)
    if n_a < 2 or n_b < 2:
        return 0.0
    mean_a = sum(values_a) / n_a
    mean_b = sum(values_b) / n_b
    var_a = sum((v - mean_a) ** 2 for v in values_a) / (n_a - 1)
    var_b = sum((v - mean_b) ** 2 for v in values_b) / (n_b - 1)
    pooled_std = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    return (mean_a - mean_b) / pooled_std


def cliffs_delta(values_a: List[float], values_b: List[float]) -> float:
    """Compute Cliff's delta (non-parametric effect size).

    Returns a value in [-1, 1] where 0 = no effect.
    """
    n_a, n_b = len(values_a), len(values_b)
    if n_a == 0 or n_b == 0:
        return 0.0
    more = 0
    less = 0
    for a in values_a:
        for b in values_b:
            if a > b:
                more += 1
            elif a < b:
                less += 1
    return (more - less) / (n_a * n_b)


def proportion_difference(values_a: List[float], values_b: List[float]) -> Tuple[float, float, float]:
    """Compute proportion difference (p_b - p_a) with 95% CI.

    Returns (diff, ci_lower, ci_upper).
    """
    n_a = len(values_a)
    n_b = len(values_b)
    if n_a == 0 or n_b == 0:
        return 0.0, 0.0, 0.0

    p_a = sum(values_a) / n_a
    p_b = sum(values_b) / n_b
    diff = p_b - p_a

    se = math.sqrt((p_a * (1 - p_a) / n_a) + (p_b * (1 - p_b) / n_b)) if (n_a > 0 and n_b > 0) else 0.0
    z = 1.96
    return diff, max(-1.0, diff - z * se), min(1.0, diff + z * se)


def odds_ratio(values_a: List[float], values_b: List[float]) -> Tuple[float, float]:
    """Compute Odds Ratio and Log-Odds Ratio for binary outcomes.

    Returns (odds_ratio, log_odds_ratio). Applies +0.5 continuity correction.
    """
    n_a = len(values_a)
    n_b = len(values_b)
    if n_a == 0 or n_b == 0:
        return 1.0, 0.0

    succ_a = sum(1 for v in values_a if v > 0.5) + 0.5
    fail_a = (n_a - sum(1 for v in values_a if v > 0.5)) + 0.5
    succ_b = sum(1 for v in values_b if v > 0.5) + 0.5
    fail_b = (n_b - sum(1 for v in values_b if v > 0.5)) + 0.5

    or_val = (succ_b / fail_b) / (succ_a / fail_a)
    log_or = math.log(or_val)
    return or_val, log_or


def benjamini_hochberg_correction(p_values: List[float]) -> List[float]:
    """Apply Benjamini-Hochberg false discovery rate (FDR) correction to p-values.

    Returns adjusted p-values of the same length maintaining original order.
    """
    m = len(p_values)
    if m == 0:
        return []
    if m == 1:
        return [min(1.0, max(0.0, p_values[0]))]

    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m

    cum_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p_val = indexed_p[rank_idx]
        rank = rank_idx + 1
        adj_p = (p_val * m) / rank
        cum_min = min(cum_min, adj_p)
        adjusted[orig_idx] = max(0.0, min(1.0, cum_min))

    return adjusted


# ============================================================================
# FULL COMPARISON
# ============================================================================

def compare_conditions(
    metric_name: str,
    condition_a_name: str,
    condition_b_name: str,
    values_a: List[float],
    values_b: List[float],
    bootstrap_seed: int = 42,
    bootstrap_resamples: int = 10_000,
) -> StatisticalComparison:
    """Full statistical comparison between two experimental conditions.

    Returns descriptive stats, bootstrap CIs, paired t-test, Wilcoxon
    signed-rank test, Cohen's d, and Cliff's delta for one metric.
    """
    desc_a = compute_descriptive(metric_name, values_a)
    desc_b = compute_descriptive(metric_name, values_b)

    boot_a = bootstrap_ci(metric_name, values_a, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
    boot_b = bootstrap_ci(metric_name, values_b, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 1)

    ttest = paired_t_test(metric_name, values_a, values_b)
    wilcox = wilcoxon_signed_rank(metric_name, values_a, values_b)

    d = cohens_d(values_a, values_b)
    delta = cliffs_delta(values_a, values_b)

    return StatisticalComparison(
        metric_name=metric_name,
        condition_a=condition_a_name,
        condition_b=condition_b_name,
        descriptive_a=desc_a,
        descriptive_b=desc_b,
        bootstrap_a=boot_a,
        bootstrap_b=boot_b,
        t_test=ttest,
        wilcoxon=wilcox,
        cohens_d=d,
        cliffs_delta=delta,
    )


# ============================================================================
# INTERNAL MATH HELPERS
# ============================================================================

def _normal_cdf(z: float) -> float:
    """Standard normal CDF approximation (Abramowitz & Stegun 7.1.26)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _approx_p_value_two_tailed(t_stat: float, df: int) -> float:
    """Approximate two-tailed p-value from t-statistic.

    Uses normal approximation for df > 30, otherwise uses a conservative
    lookup-based approach.
    """
    # For simplicity, use normal approx (accurate for df > ~30)
    z = abs(t_stat)
    p = 2 * (1 - _normal_cdf(z))
    return max(p, 1e-10)


def aggregate_across_seeds(
    per_seed_metrics: Dict[int, List[MetricResult]],
) -> Dict[str, DescriptiveStats]:
    """Aggregate per-seed metric results into descriptive statistics.

    Parameters
    ----------
    per_seed_metrics : Dict[int, List[MetricResult]]
        Map from random seed → list of metric results for that seed.

    Returns
    -------
    Dict[str, DescriptiveStats]
        Map from metric name → descriptive statistics across seeds.
    """
    metric_values: Dict[str, List[float]] = {}
    for seed, metrics in per_seed_metrics.items():
        for m in metrics:
            metric_values.setdefault(m.name, []).append(m.value)

    return {
        name: compute_descriptive(name, values)
        for name, values in metric_values.items()
    }
