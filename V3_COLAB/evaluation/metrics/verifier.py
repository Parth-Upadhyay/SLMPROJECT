"""
Runtime Verifier Evaluation Metrics
=====================================

Evaluates the quality of runtime invariant verification: per-type violation
counts, violation precision / recall / F1 (against ground-truth violations),
and average severity.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Verifier")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


# Severity ordinal for averaging
_SEVERITY_MAP: Dict[str, float] = {
    "INFO": 1.0,
    "WARNING": 2.0,
    "ERROR": 3.0,
    "CRITICAL": 4.0,
}


class VerifierMetrics:
    """Runtime verification evaluation suite."""

    @property
    def name(self) -> str:
        return "verifier"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        # Violation type counters
        type_counter: Counter[str] = Counter()
        severity_values: List[float] = []

        # For precision / recall against ground-truth violations
        all_predicted: List[str] = []
        all_ground_truth: List[str] = []

        for trace in traces:
            for snap in trace.verification_history:
                for vname in snap.violation_names:
                    type_counter[vname] += 1
                for sev in snap.violation_severities:
                    severity_values.append(_SEVERITY_MAP.get(sev.upper(), 2.0))

                all_predicted.extend(snap.violation_names)
                all_ground_truth.extend(snap.ground_truth_violations)

        # ── Per-type violation counts ─────────────────────────────
        violation_categories = [
            ("invariant_violations", ["ForwardProgressInvariant", "LoopInvariant", "TokenGrowthInvariant",
                                       "ReasoningLengthInvariant", "HealthRangeInvariant",
                                       "TransitionConsistencyInvariant"]),
            ("forward_progress_violations", ["ForwardProgressInvariant"]),
            ("loop_violations", ["LoopInvariant"]),
            ("checkpoint_violations", ["CheckpointConsistencyInvariant"]),
            ("memory_violations", ["MemoryConsistencyInvariant"]),
            ("controller_violations", ["ControllerConsistencyInvariant"]),
            ("tool_violations", ["ToolConsistencyInvariant"]),
            ("retrieval_violations", ["RetrievalConsistencyInvariant"]),
        ]

        total_violations = sum(type_counter.values())
        results.append(MetricResult("total_violations", float(total_violations), timestamp=now))

        for metric_name, invariant_names in violation_categories:
            count = sum(type_counter.get(inv, 0) for inv in invariant_names)
            results.append(MetricResult(metric_name, float(count), timestamp=now))

        # ── Violation Precision / Recall / F1 ─────────────────────
        pred_set = set(all_predicted)
        gt_set = set(all_ground_truth)

        if pred_set or gt_set:
            tp = len(pred_set & gt_set)
            fp = len(pred_set - gt_set)
            fn = len(gt_set - pred_set)

            prec = _safe_div(tp, tp + fp)
            rec = _safe_div(tp, tp + fn)
            f1 = _safe_div(2 * prec * rec, prec + rec)

            results.append(MetricResult("violation_precision", prec, timestamp=now))
            results.append(MetricResult("violation_recall", rec, timestamp=now))
            results.append(MetricResult("violation_f1", f1, timestamp=now))
        else:
            results.append(MetricResult("violation_precision", 1.0, timestamp=now))
            results.append(MetricResult("violation_recall", 1.0, timestamp=now))
            results.append(MetricResult("violation_f1", 1.0, timestamp=now))

        # ── Average Severity ──────────────────────────────────────
        avg_sev = _safe_div(sum(severity_values), len(severity_values)) if severity_values else 0.0
        results.append(MetricResult("avg_severity", avg_sev, timestamp=now))

        logger.info(
            "VerifierMetrics: total_violations=%d, avg_severity=%.2f",
            total_violations, avg_sev,
        )
        return results
