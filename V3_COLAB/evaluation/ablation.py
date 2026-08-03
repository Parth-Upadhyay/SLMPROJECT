"""
Ablation Studies
=================

Progressive architecture evaluation, leave-one-out component ablation,
estimator ablation, and module contribution analysis with publication-ready
tables.

The ablation engine does **not** run inference — it groups and filters
pre-computed ``ExecutionTrace`` objects by their ``ablation_label`` field
and computes comparative metrics.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.exceptions import AblationError
from V3_COLAB.evaluation.metrics import compute_all_metrics
from V3_COLAB.evaluation.statistics import (
    StatisticalComparison,
    cohens_d,
    cliffs_delta,
    compare_conditions,
    compute_descriptive,
)
from V3_COLAB.evaluation.types import (
    AblationMode,
    ExecutionTrace,
    MetricResult,
    SignificanceLevel,
)

logger = logging.getLogger("EvalAblation")


# ============================================================================
# PROGRESSIVE ARCHITECTURE STAGES
# ============================================================================

PROGRESSIVE_STAGES: List[str] = [
    "single_slm",
    "council_v2",
    "council_v3",
    "council_checkpoints",
    "council_checkpoints_memory",
    "council_checkpoints_memory_prm",
    "council_checkpoints_memory_prm_health",
    "council_checkpoints_memory_prm_health_pcse",
    "council_checkpoints_memory_prm_health_verifier",
    "council_checkpoints_memory_prm_health_pcse_verifier_controller",
    "full_architecture",
]

LEAVE_ONE_OUT_COMPONENTS: List[str] = [
    "checkpoints",
    "memory",
    "prm",
    "health_monitor",
    "pcse",
    "runtime_verifier",
    "controller",
    "synthesizer",
    "skeptic",
    "strategist",
]


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ContributionRow:
    """One row of a module contribution analysis table."""
    component: str
    baseline_label: str
    variant_label: str
    absolute_accuracy_change: float
    relative_accuracy_change: float
    latency_diff_ms: float
    token_diff: float
    memory_diff_bytes: float
    health_score_diff: float
    failure_prediction_diff: float
    intervention_diff: float
    p_value_ttest: float
    p_value_wilcoxon: float
    cohens_d: float
    cliffs_delta: float
    significance: SignificanceLevel


@dataclass
class AblationResult:
    """Result of a complete ablation study."""
    mode: AblationMode
    stages: List[str]
    per_stage_metrics: Dict[str, List[MetricResult]]
    comparisons: List[StatisticalComparison]
    contributions: List[ContributionRow]
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# HELPERS
# ============================================================================

def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _get_metric_value(metrics: List[MetricResult], name: str) -> float:
    """Extract a metric value by name, returning 0.0 if not found."""
    for m in metrics:
        if m.name == name:
            return m.value
    return 0.0


def _significance_level(p: float) -> SignificanceLevel:
    """Map p-value to publication significance marker."""
    if p < 0.001:
        return SignificanceLevel.HIGHLY_SIGNIFICANT
    if p < 0.01:
        return SignificanceLevel.VERY_SIGNIFICANT
    if p < 0.05:
        return SignificanceLevel.SIGNIFICANT
    if p < 0.10:
        return SignificanceLevel.MARGINAL
    return SignificanceLevel.NOT_SIGNIFICANT


# ============================================================================
# CORE ABLATION ENGINE
# ============================================================================

class AblationEngine:
    """Runs ablation studies over pre-computed execution traces.

    The engine groups traces by ``ablation_label`` and computes metrics
    + statistical comparisons for each pair of adjacent stages.
    """

    def run_progressive(
        self,
        traces: Sequence[ExecutionTrace],
        stages: Sequence[str] | None = None,
    ) -> AblationResult:
        """Run a progressive architecture ablation.

        Each stage in ``stages`` must match the ``ablation_label`` of at least
        one trace.
        """
        stage_list = list(stages) if stages else PROGRESSIVE_STAGES
        return self._run_ablation(traces, AblationMode.PROGRESSIVE, stage_list)

    def run_leave_one_out(
        self,
        traces: Sequence[ExecutionTrace],
        components: Sequence[str] | None = None,
    ) -> AblationResult:
        """Run a leave-one-out component ablation.

        ``components`` lists the components to remove one at a time.
        Traces with ``ablation_label == "full_architecture"`` serve as baseline,
        and traces with ``ablation_label == "minus_<component>"`` are the variants.
        """
        comp_list = list(components) if components else LEAVE_ONE_OUT_COMPONENTS
        labels = ["full_architecture"] + [f"minus_{c}" for c in comp_list]
        return self._run_ablation(traces, AblationMode.LEAVE_ONE_OUT, labels)

    def run_estimator(
        self,
        traces: Sequence[ExecutionTrace],
        estimator_names: Sequence[str] | None = None,
    ) -> AblationResult:
        """Run an estimator comparison ablation.

        ``estimator_names`` lists the estimator labels (e.g. ``["rule_based", "dtmc"]``).
        No estimator-specific logic — purely label-based grouping.
        """
        if estimator_names is None:
            estimator_names = ["rule_based", "dtmc"]
        return self._run_ablation(traces, AblationMode.ESTIMATOR, list(estimator_names))

    def _run_ablation(
        self,
        traces: Sequence[ExecutionTrace],
        mode: AblationMode,
        labels: List[str],
    ) -> AblationResult:
        """Internal: group traces by label, compute metrics, run comparisons."""
        grouped: Dict[str, List[ExecutionTrace]] = {label: [] for label in labels}
        for trace in traces:
            if trace.ablation_label in grouped:
                grouped[trace.ablation_label].append(trace)

        # Compute per-stage metrics
        per_stage_metrics: Dict[str, List[MetricResult]] = {}
        for label in labels:
            stage_traces = grouped.get(label, [])
            if stage_traces:
                per_stage_metrics[label] = compute_all_metrics(stage_traces)
            else:
                per_stage_metrics[label] = []
                logger.warning("No traces found for ablation label '%s'.", label)

        # Pairwise comparisons between adjacent stages
        comparisons: List[StatisticalComparison] = []
        contributions: List[ContributionRow] = []

        for i in range(1, len(labels)):
            baseline_label = labels[i - 1] if mode == AblationMode.PROGRESSIVE else labels[0]
            variant_label = labels[i]

            baseline_traces = grouped.get(baseline_label, [])
            variant_traces = grouped.get(variant_label, [])

            if not baseline_traces or not variant_traces:
                continue

            # Compute contribution row
            contribution = self._compute_contribution(
                baseline_label=baseline_label,
                variant_label=variant_label,
                baseline_metrics=per_stage_metrics.get(baseline_label, []),
                variant_metrics=per_stage_metrics.get(variant_label, []),
                baseline_traces=baseline_traces,
                variant_traces=variant_traces,
            )
            contributions.append(contribution)

            # Statistical comparison on accuracy
            baseline_acc = [1.0 if t.is_correct else 0.0 for t in baseline_traces]
            variant_acc = [1.0 if t.is_correct else 0.0 for t in variant_traces]

            min_len = min(len(baseline_acc), len(variant_acc))
            if min_len >= 2:
                comp = compare_conditions(
                    metric_name="accuracy",
                    condition_a_name=baseline_label,
                    condition_b_name=variant_label,
                    values_a=baseline_acc[:min_len],
                    values_b=variant_acc[:min_len],
                )
                comparisons.append(comp)

        logger.info("Ablation study (%s): %d stages, %d comparisons.", mode.value, len(labels), len(comparisons))

        return AblationResult(
            mode=mode,
            stages=labels,
            per_stage_metrics=per_stage_metrics,
            comparisons=comparisons,
            contributions=contributions,
        )

    def _compute_contribution(
        self,
        baseline_label: str,
        variant_label: str,
        baseline_metrics: List[MetricResult],
        variant_metrics: List[MetricResult],
        baseline_traces: List[ExecutionTrace],
        variant_traces: List[ExecutionTrace],
    ) -> ContributionRow:
        """Compute a single module contribution row."""
        b_acc = _get_metric_value(baseline_metrics, "accuracy")
        v_acc = _get_metric_value(variant_metrics, "accuracy")
        abs_change = v_acc - b_acc
        rel_change = _safe_div(abs_change, b_acc) if b_acc else 0.0

        b_lat = _get_metric_value(baseline_metrics, "avg_latency_ms")
        v_lat = _get_metric_value(variant_metrics, "avg_latency_ms")

        b_tok = _get_metric_value(baseline_metrics, "total_tokens")
        v_tok = _get_metric_value(variant_metrics, "total_tokens")

        b_mem = _get_metric_value(baseline_metrics, "peak_memory_bytes")
        v_mem = _get_metric_value(variant_metrics, "peak_memory_bytes")

        b_health = _get_metric_value(baseline_metrics, "avg_health_score")
        v_health = _get_metric_value(variant_metrics, "avg_health_score")

        b_fail = _get_metric_value(baseline_metrics, "prediction_f1")
        v_fail = _get_metric_value(variant_metrics, "prediction_f1")

        b_int = _get_metric_value(baseline_metrics, "intervention_count")
        v_int = _get_metric_value(variant_metrics, "intervention_count")

        # Statistical significance
        baseline_acc_list = [1.0 if t.is_correct else 0.0 for t in baseline_traces]
        variant_acc_list = [1.0 if t.is_correct else 0.0 for t in variant_traces]
        min_len = min(len(baseline_acc_list), len(variant_acc_list))

        if min_len >= 2:
            from V3_COLAB.evaluation.statistics import paired_t_test, wilcoxon_signed_rank
            ttest = paired_t_test("accuracy", baseline_acc_list[:min_len], variant_acc_list[:min_len])
            wilcox = wilcoxon_signed_rank("accuracy", baseline_acc_list[:min_len], variant_acc_list[:min_len])
            p_ttest = ttest.p_value
            p_wilcox = wilcox.p_value
            d = cohens_d(baseline_acc_list[:min_len], variant_acc_list[:min_len])
            delta = cliffs_delta(baseline_acc_list[:min_len], variant_acc_list[:min_len])
        else:
            p_ttest = 1.0
            p_wilcox = 1.0
            d = 0.0
            delta = 0.0

        sig = _significance_level(min(p_ttest, p_wilcox))

        return ContributionRow(
            component=variant_label,
            baseline_label=baseline_label,
            variant_label=variant_label,
            absolute_accuracy_change=abs_change,
            relative_accuracy_change=rel_change,
            latency_diff_ms=v_lat - b_lat,
            token_diff=v_tok - b_tok,
            memory_diff_bytes=v_mem - b_mem,
            health_score_diff=v_health - b_health,
            failure_prediction_diff=v_fail - b_fail,
            intervention_diff=v_int - b_int,
            p_value_ttest=p_ttest,
            p_value_wilcoxon=p_wilcox,
            cohens_d=d,
            cliffs_delta=delta,
            significance=sig,
        )
