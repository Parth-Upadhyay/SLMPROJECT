"""
Controller / Intervention Quality Metrics
===========================================

Evaluates adaptive intervention quality: intervention count, success/failure
counts, recovery rate, per-action success rates, average recovery time, and
intervention cost.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Controller")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class ControllerMetrics:
    """Adaptive Cognitive Orchestrator (ACO) evaluation suite."""

    @property
    def name(self) -> str:
        return "controller"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        total_interventions = 0
        successful = 0
        failed = 0
        recovery_times: List[float] = []
        costs: List[float] = []

        action_success: Counter[str] = Counter()
        action_total: Counter[str] = Counter()

        for trace in traces:
            for snap in trace.controller_decisions:
                total_interventions += 1
                action_total[snap.action] += 1

                if snap.success:
                    successful += 1
                    action_success[snap.action] += 1
                else:
                    failed += 1

                if snap.recovery_time_ms > 0:
                    recovery_times.append(snap.recovery_time_ms)
                costs.append(snap.cost)

        if total_interventions == 0:
            logger.info("No controller decisions found; controller metrics skipped.")
            return results

        results.append(MetricResult("intervention_count", float(total_interventions), timestamp=now))
        results.append(MetricResult("successful_interventions", float(successful), timestamp=now))
        results.append(MetricResult("failed_interventions", float(failed), timestamp=now))
        results.append(MetricResult(
            "recovery_rate",
            _safe_div(successful, total_interventions),
            timestamp=now,
        ))

        # ── Per-action success rates ──────────────────────────────
        rollback_total = action_total.get("ROLLBACK_CHECKPOINT", 0)
        replan_total = action_total.get("REQUEST_REPLAN", 0)
        retrieval_total = action_total.get("REQUEST_RETRIEVAL", 0)
        continue_total = action_total.get("CONTINUE", 0)

        results.append(MetricResult(
            "rollback_success",
            _safe_div(action_success.get("ROLLBACK_CHECKPOINT", 0), rollback_total),
            metadata={"total": rollback_total},
            timestamp=now,
        ))
        results.append(MetricResult(
            "replan_success",
            _safe_div(action_success.get("REQUEST_REPLAN", 0), replan_total),
            metadata={"total": replan_total},
            timestamp=now,
        ))
        results.append(MetricResult(
            "retrieval_success",
            _safe_div(action_success.get("REQUEST_RETRIEVAL", 0), retrieval_total),
            metadata={"total": retrieval_total},
            timestamp=now,
        ))
        results.append(MetricResult(
            "continue_accuracy",
            _safe_div(action_success.get("CONTINUE", 0), continue_total),
            metadata={"total": continue_total},
            timestamp=now,
        ))

        # ── Average Recovery Time ─────────────────────────────────
        avg_recovery = _safe_div(sum(recovery_times), len(recovery_times)) if recovery_times else 0.0
        results.append(MetricResult("avg_recovery_time_ms", avg_recovery, timestamp=now))

        # ── Intervention Cost ─────────────────────────────────────
        total_cost = sum(costs)
        results.append(MetricResult("total_intervention_cost", total_cost, timestamp=now))

        logger.info(
            "ControllerMetrics: interventions=%d, recovery_rate=%.4f, avg_recovery=%.2fms",
            total_interventions,
            _safe_div(successful, total_interventions),
            avg_recovery,
        )
        return results
