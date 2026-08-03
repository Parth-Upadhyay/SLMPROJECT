"""
Long-Running Stability Metrics
================================

Evaluates stability over extended execution horizons (20, 50, 100, 200
checkpoints): accuracy drift, health drift, state drift, memory growth,
checkpoint growth, failure frequency, and recovery frequency.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult, StabilityHorizon

logger = logging.getLogger("EvalMetrics.Stability")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _linear_slope(values: List[float]) -> float:
    """Compute the least-squares linear slope of a time series."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    numerator = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    return _safe_div(numerator, denominator)


class StabilityMetrics:
    """Long-running stability evaluation suite.

    For each configured horizon (20, 50, 100, 200 checkpoints), computes
    drift and growth metrics using only traces that have at least that
    many checkpoints.
    """

    def __init__(
        self,
        horizons: Sequence[StabilityHorizon] | None = None,
    ) -> None:
        self._horizons = list(horizons) if horizons else list(StabilityHorizon)

    @property
    def name(self) -> str:
        return "stability"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        for horizon in self._horizons:
            h = horizon.value
            prefix = f"stability_{h}cp"

            # Filter traces with enough checkpoints
            eligible = [
                t for t in traces
                if len(t.health_history) >= h or len(t.telemetry_history) >= h
            ]

            if not eligible:
                logger.info("No traces with ≥%d checkpoints for stability horizon %d.", h, h)
                continue

            # ── Accuracy Drift ────────────────────────────────────
            # Measure accuracy in first-half vs second-half windows
            if len(eligible) >= 2:
                mid = len(eligible) // 2
                first_half_acc = _safe_div(
                    sum(1 for t in eligible[:mid] if t.is_correct),
                    mid,
                )
                second_half_acc = _safe_div(
                    sum(1 for t in eligible[mid:] if t.is_correct),
                    len(eligible) - mid,
                )
                accuracy_drift = second_half_acc - first_half_acc
            else:
                accuracy_drift = 0.0
            results.append(MetricResult(f"{prefix}_accuracy_drift", accuracy_drift, timestamp=now))

            # ── Health Drift (slope of health scores) ─────────────
            health_slopes: List[float] = []
            for trace in eligible:
                scores = [s.health_score for s in trace.health_history[:h]]
                if len(scores) >= 2:
                    health_slopes.append(_linear_slope(scores))
            avg_health_drift = _safe_div(sum(health_slopes), len(health_slopes)) if health_slopes else 0.0
            results.append(MetricResult(f"{prefix}_health_drift", avg_health_drift, timestamp=now))

            # ── State Drift (unique states / total) ───────────────
            state_diversities: List[float] = []
            for trace in eligible:
                states = [s.predicted_state for s in trace.state_history[:h]]
                if states:
                    state_diversities.append(len(set(states)) / len(states))
            avg_state_drift = _safe_div(sum(state_diversities), len(state_diversities)) if state_diversities else 0.0
            results.append(MetricResult(f"{prefix}_state_drift", avg_state_drift, timestamp=now))

            # ── Memory Growth (slope of token counts) ─────────────
            memory_slopes: List[float] = []
            for trace in eligible:
                tokens = [s.token_count for s in trace.telemetry_history[:h]]
                if len(tokens) >= 2:
                    memory_slopes.append(_linear_slope([float(t) for t in tokens]))
            avg_memory_growth = _safe_div(sum(memory_slopes), len(memory_slopes)) if memory_slopes else 0.0
            results.append(MetricResult(f"{prefix}_memory_growth", avg_memory_growth, timestamp=now))

            # ── Checkpoint Growth (slope of latencies) ────────────
            latency_slopes: List[float] = []
            for trace in eligible:
                latencies = [s.latency_ms for s in trace.telemetry_history[:h]]
                if len(latencies) >= 2:
                    latency_slopes.append(_linear_slope(latencies))
            avg_checkpoint_growth = _safe_div(
                sum(latency_slopes), len(latency_slopes),
            ) if latency_slopes else 0.0
            results.append(MetricResult(f"{prefix}_checkpoint_growth", avg_checkpoint_growth, timestamp=now))

            # ── Failure Frequency ─────────────────────────────────
            total_failures = 0
            total_predictions = 0
            for trace in eligible:
                for fp in trace.failure_predictions[:h]:
                    total_predictions += 1
                    if fp.actual_failure:
                        total_failures += 1
            results.append(MetricResult(
                f"{prefix}_failure_frequency",
                _safe_div(total_failures, total_predictions),
                timestamp=now,
            ))

            # ── Recovery Frequency ────────────────────────────────
            total_recoveries = 0
            total_ctrl = 0
            for trace in eligible:
                for cd in trace.controller_decisions[:h]:
                    total_ctrl += 1
                    if cd.success and cd.action != "CONTINUE":
                        total_recoveries += 1
            results.append(MetricResult(
                f"{prefix}_recovery_frequency",
                _safe_div(total_recoveries, total_ctrl),
                timestamp=now,
            ))

        logger.info("StabilityMetrics: computed for horizons %s.", [h.value for h in self._horizons])
        return results
