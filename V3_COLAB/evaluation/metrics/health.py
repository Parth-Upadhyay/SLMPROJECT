"""
Cognitive Health Evaluation Metrics
====================================

Evaluates cognitive health monitoring quality: average health score,
worst health score, health stability, health variance, degradation rate,
recovery rate, and time below threshold.
"""

from __future__ import annotations

import logging
import math
import time
from typing import List, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Health")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class HealthMetrics:
    """Cognitive health monitoring quality metrics.

    Parameters
    ----------
    health_threshold : float
        Threshold below which a checkpoint is considered "unhealthy".
    """

    def __init__(self, health_threshold: float = 0.5) -> None:
        self._threshold = health_threshold

    @property
    def name(self) -> str:
        return "health"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        all_scores: List[float] = []
        per_trace_scores: List[List[float]] = []
        total_below_threshold = 0
        total_snapshots = 0

        for trace in traces:
            trace_scores: List[float] = []
            for snap in trace.health_history:
                all_scores.append(snap.health_score)
                trace_scores.append(snap.health_score)
                total_snapshots += 1
                if snap.health_score < self._threshold:
                    total_below_threshold += 1
            if trace_scores:
                per_trace_scores.append(trace_scores)

        if not all_scores:
            logger.info("No health snapshots found; health metrics skipped.")
            return results

        n = len(all_scores)

        # ── Average & Worst ───────────────────────────────────────
        avg_health = _safe_div(sum(all_scores), n)
        worst_health = min(all_scores)
        results.append(MetricResult("avg_health_score", avg_health, timestamp=now))
        results.append(MetricResult("worst_health_score", worst_health, timestamp=now))

        # ── Stability = 1 - normalised std dev ────────────────────
        mean = avg_health
        variance = _safe_div(sum((s - mean) ** 2 for s in all_scores), n)
        std_dev = math.sqrt(variance)
        stability = max(0.0, 1.0 - std_dev)
        results.append(MetricResult("health_stability", stability, timestamp=now))
        results.append(MetricResult("health_variance", variance, timestamp=now))

        # ── Degradation & Recovery rates ──────────────────────────
        degradation_events = 0
        recovery_events = 0
        for scores in per_trace_scores:
            for i in range(1, len(scores)):
                delta = scores[i] - scores[i - 1]
                if delta < -0.1:
                    degradation_events += 1
                elif delta > 0.1:
                    recovery_events += 1

        total_transitions = sum(max(0, len(s) - 1) for s in per_trace_scores)
        results.append(MetricResult(
            "health_degradation_rate",
            _safe_div(degradation_events, total_transitions),
            timestamp=now,
        ))
        results.append(MetricResult(
            "health_recovery_rate",
            _safe_div(recovery_events, total_transitions),
            timestamp=now,
        ))

        # ── Time below threshold ──────────────────────────────────
        results.append(MetricResult(
            "time_below_threshold",
            _safe_div(total_below_threshold, total_snapshots),
            metadata={"threshold": self._threshold},
            timestamp=now,
        ))

        logger.info("HealthMetrics: avg=%.4f, worst=%.4f, stability=%.4f", avg_health, worst_health, stability)
        return results
