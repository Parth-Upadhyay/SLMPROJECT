"""
Standard Performance Metrics
=============================

Accuracy, Exact Match, F1, Pass@1, latency percentiles, token usage,
estimated cost, memory usage, and throughput.

All costs are computed using the injectable ``TokenCostTable``
(``DEFAULT_COST_TABLE`` from ``types.py``).
"""

from __future__ import annotations

import logging
import math
import re
import string
import time
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.exceptions import MetricError
from V3_COLAB.evaluation.types import (
    DEFAULT_COST_TABLE,
    ExecutionTrace,
    MetricResult,
    ModelCostEntry,
)

logger = logging.getLogger("EvalMetrics.Standard")


# ============================================================================
# HELPERS
# ============================================================================

def _safe_div(num: float, den: float) -> float:
    """Return ``num / den`` or ``0.0`` on zero-division."""
    return num / den if den else 0.0


def _percentile(values: List[float], p: float) -> float:
    """Compute the *p*-th percentile of a sorted list (0–100 scale)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_vals):
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/whitespace for exact-match comparison."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    exclude = set(string.punctuation)
    return "".join(ch for ch in text if ch not in exclude).strip()


def _token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between prediction and ground truth."""
    pred_toks = _normalize_text(prediction).split()
    gt_toks = _normalize_text(ground_truth).split()
    if not pred_toks and not gt_toks:
        return 1.0
    if not pred_toks or not gt_toks:
        return 0.0
    common = set(pred_toks) & set(gt_toks)
    if not common:
        return 0.0
    precision = len(common) / len(pred_toks)
    recall = len(common) / len(gt_toks)
    return 2 * precision * recall / (precision + recall)


# ============================================================================
# STANDARD METRICS
# ============================================================================

class StandardMetrics:
    """Computes the core performance metrics expected in any ML evaluation.

    Metrics
    -------
    accuracy, exact_match, f1, pass_at_1,
    avg_latency_ms, median_latency_ms, p95_latency_ms, total_runtime_ms,
    total_prompt_tokens, total_completion_tokens, total_tokens,
    estimated_cost_usd,
    avg_memory_bytes, peak_memory_bytes,
    throughput_samples_per_sec
    """

    def __init__(
        self,
        cost_table: Dict[str, ModelCostEntry] | None = None,
    ) -> None:
        self._cost_table = cost_table if cost_table is not None else DEFAULT_COST_TABLE

    @property
    def name(self) -> str:
        return "standard"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        """Compute all standard metrics over the given traces."""
        if not traces:
            logger.warning("StandardMetrics.compute called with empty traces.")
            return []

        now = time.time()
        results: List[MetricResult] = []
        n = len(traces)

        # ── Accuracy / EM / F1 ────────────────────────────────────
        correct = sum(1 for t in traces if t.is_correct)
        em_count = sum(
            1 for t in traces
            if _normalize_text(t.prediction) == _normalize_text(t.ground_truth)
        )
        f1_scores = [_token_f1(t.prediction, t.ground_truth) for t in traces]

        results.append(MetricResult("accuracy", _safe_div(correct, n), timestamp=now))
        results.append(MetricResult("exact_match", _safe_div(em_count, n), timestamp=now))
        results.append(MetricResult("f1", _safe_div(sum(f1_scores), n), timestamp=now))
        results.append(MetricResult("pass_at_1", _safe_div(correct, n), timestamp=now))

        # ── Latency ───────────────────────────────────────────────
        latencies = [t.total_latency_ms for t in traces]
        results.append(MetricResult("avg_latency_ms", _safe_div(sum(latencies), n), timestamp=now))
        results.append(MetricResult("median_latency_ms", _percentile(latencies, 50), timestamp=now))
        results.append(MetricResult("p95_latency_ms", _percentile(latencies, 95), timestamp=now))
        results.append(MetricResult("total_runtime_ms", sum(latencies), timestamp=now))

        # ── Tokens ────────────────────────────────────────────────
        total_prompt = sum(t.prompt_tokens for t in traces)
        total_completion = sum(t.completion_tokens for t in traces)
        total_tokens = sum(t.total_tokens for t in traces)

        results.append(MetricResult("total_prompt_tokens", float(total_prompt), timestamp=now))
        results.append(MetricResult("total_completion_tokens", float(total_completion), timestamp=now))
        results.append(MetricResult("total_tokens", float(total_tokens), timestamp=now))

        # ── Estimated Cost ────────────────────────────────────────
        total_cost = 0.0
        for trace in traces:
            entry = self._cost_table.get(trace.model_name)
            if entry:
                total_cost += (
                    trace.prompt_tokens * entry.input_cost_per_token
                    + trace.completion_tokens * entry.output_cost_per_token
                )
        results.append(MetricResult(
            "estimated_cost_usd",
            total_cost,
            metadata={"cost_table_size": len(self._cost_table)},
            timestamp=now,
        ))

        # ── Memory ────────────────────────────────────────────────
        memory_usages = [t.memory_usage_bytes for t in traces if t.memory_usage_bytes > 0]
        peak_memories = [t.peak_memory_bytes for t in traces if t.peak_memory_bytes > 0]

        results.append(MetricResult(
            "avg_memory_bytes",
            _safe_div(sum(memory_usages), len(memory_usages)) if memory_usages else 0.0,
            timestamp=now,
        ))
        results.append(MetricResult(
            "peak_memory_bytes",
            float(max(peak_memories)) if peak_memories else 0.0,
            timestamp=now,
        ))

        # ── Throughput ────────────────────────────────────────────
        total_runtime_sec = sum(latencies) / 1000.0
        results.append(MetricResult(
            "throughput_samples_per_sec",
            _safe_div(n, total_runtime_sec),
            timestamp=now,
        ))

        logger.info(
            "StandardMetrics: accuracy=%.4f, em=%.4f, f1=%.4f, cost=$%.6f",
            results[0].value,
            results[1].value,
            results[2].value,
            total_cost,
        )
        return results
