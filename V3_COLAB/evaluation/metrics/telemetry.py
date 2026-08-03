"""
Runtime Telemetry Metrics
==========================

Per-checkpoint telemetry evaluation: reasoning length, latency, token count,
retrieval count, tool calls, entropy, semantic similarity, loop score,
reasoning depth, and checkpoint frequency.
"""

from __future__ import annotations

import logging
import time
from typing import List, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Telemetry")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class TelemetryMetrics:
    """Aggregates per-checkpoint telemetry signals across traces."""

    @property
    def name(self) -> str:
        return "telemetry"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        all_reasoning_lengths: List[int] = []
        all_latencies: List[float] = []
        all_token_counts: List[int] = []
        all_retrieval_counts: List[int] = []
        all_tool_calls: List[int] = []
        all_entropies: List[float] = []
        all_similarities: List[float] = []
        all_loop_scores: List[float] = []
        all_reasoning_depths: List[int] = []
        all_checkpoint_frequencies: List[float] = []

        for trace in traces:
            for snap in trace.telemetry_history:
                all_reasoning_lengths.append(snap.reasoning_length)
                all_latencies.append(snap.latency_ms)
                all_token_counts.append(snap.token_count)
                all_retrieval_counts.append(snap.retrieval_count)
                all_tool_calls.append(snap.tool_calls)
                all_entropies.append(snap.entropy)
                all_similarities.append(snap.semantic_similarity)
                all_loop_scores.append(snap.loop_score)
                all_reasoning_depths.append(snap.reasoning_depth)
                all_checkpoint_frequencies.append(snap.checkpoint_frequency)

        n = len(all_reasoning_lengths)
        if n == 0:
            logger.info("No telemetry snapshots found; telemetry metrics skipped.")
            return results

        results.append(MetricResult("avg_reasoning_length", _safe_div(sum(all_reasoning_lengths), n), timestamp=now))
        results.append(MetricResult("avg_checkpoint_latency_ms", _safe_div(sum(all_latencies), n), timestamp=now))
        results.append(MetricResult("avg_checkpoint_tokens", _safe_div(sum(all_token_counts), n), timestamp=now))
        results.append(MetricResult("avg_retrieval_count", _safe_div(sum(all_retrieval_counts), n), timestamp=now))
        results.append(MetricResult("avg_tool_calls", _safe_div(sum(all_tool_calls), n), timestamp=now))
        results.append(MetricResult("avg_entropy", _safe_div(sum(all_entropies), n), timestamp=now))
        results.append(MetricResult("avg_semantic_similarity", _safe_div(sum(all_similarities), n), timestamp=now))
        results.append(MetricResult("avg_loop_score", _safe_div(sum(all_loop_scores), n), timestamp=now))
        results.append(MetricResult("avg_reasoning_depth", _safe_div(sum(all_reasoning_depths), n), timestamp=now))
        results.append(MetricResult(
            "avg_checkpoint_frequency",
            _safe_div(sum(all_checkpoint_frequencies), n),
            timestamp=now,
        ))

        # Also report totals
        results.append(MetricResult("total_telemetry_snapshots", float(n), timestamp=now))
        results.append(MetricResult(
            "total_tool_calls",
            float(sum(all_tool_calls)),
            timestamp=now,
        ))
        results.append(MetricResult(
            "total_retrieval_requests",
            float(sum(all_retrieval_counts)),
            timestamp=now,
        ))

        logger.info("TelemetryMetrics: %d snapshots processed.", n)
        return results
