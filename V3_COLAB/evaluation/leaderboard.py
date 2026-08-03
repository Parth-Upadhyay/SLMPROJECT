"""
Leaderboard Generator
======================

Generates per-benchmark, per-model, and overall composite rankings
from evaluation results.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalLeaderboard")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass(frozen=True)
class LeaderboardEntry:
    """A single leaderboard entry."""
    rank: int
    model_name: str
    dataset_name: str
    accuracy: float
    f1: float
    avg_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    composite_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Leaderboard:
    """Complete leaderboard with per-benchmark and overall rankings."""
    per_benchmark: Dict[str, List[LeaderboardEntry]]
    per_model: Dict[str, List[LeaderboardEntry]]
    overall: List[LeaderboardEntry]
    timestamp: float = field(default_factory=time.time)


# ============================================================================
# LEADERBOARD GENERATOR
# ============================================================================

class LeaderboardGenerator:
    """Generates leaderboards from execution traces.

    Parameters
    ----------
    metric_weights : dict
        Weights for composite score computation. Keys are metric names,
        values are float weights (higher = more important). The defaults
        prioritise accuracy, then F1, with penalties for latency and cost.
    """

    def __init__(
        self,
        metric_weights: Dict[str, float] | None = None,
    ) -> None:
        self._weights = metric_weights or {
            "accuracy": 0.40,
            "f1": 0.25,
            "latency_penalty": -0.10,
            "cost_penalty": -0.05,
            "token_efficiency": -0.10,
            "health_bonus": 0.10,
        }

    def generate(
        self,
        traces: Sequence[ExecutionTrace],
        per_model_metrics: Dict[str, List[MetricResult]] | None = None,
    ) -> Leaderboard:
        """Generate the complete leaderboard from traces.

        Parameters
        ----------
        traces : Sequence[ExecutionTrace]
            All execution traces across models and datasets.
        per_model_metrics : dict, optional
            Pre-computed per-model metrics.  If ``None``, metrics are
            recomputed from traces.
        """
        # Group traces by (model, dataset)
        groups: Dict[tuple[str, str], List[ExecutionTrace]] = {}
        for t in traces:
            key = (t.model_name, t.dataset_name)
            groups.setdefault(key, []).append(t)

        entries: List[LeaderboardEntry] = []

        for (model, dataset), group_traces in groups.items():
            n = len(group_traces)
            correct = sum(1 for t in group_traces if t.is_correct)
            accuracy = _safe_div(correct, n)

            latencies = [t.total_latency_ms for t in group_traces]
            avg_latency = _safe_div(sum(latencies), n)

            total_tokens = sum(t.total_tokens for t in group_traces)
            total_cost = 0.0  # Would need cost table integration

            # Simple F1 proxy: use accuracy for now if no separate F1 available
            f1 = accuracy

            composite = self._compute_composite(
                accuracy=accuracy,
                f1=f1,
                avg_latency_ms=avg_latency,
                total_tokens=total_tokens,
                cost_usd=total_cost,
            )

            entries.append(LeaderboardEntry(
                rank=0,  # Assigned after sorting
                model_name=model,
                dataset_name=dataset,
                accuracy=accuracy,
                f1=f1,
                avg_latency_ms=avg_latency,
                total_tokens=total_tokens,
                estimated_cost_usd=total_cost,
                composite_score=composite,
                metadata={"n_samples": n},
            ))

        # ── Per-benchmark ranking ─────────────────────────────────
        per_benchmark: Dict[str, List[LeaderboardEntry]] = {}
        for entry in entries:
            per_benchmark.setdefault(entry.dataset_name, []).append(entry)

        for dataset, bench_entries in per_benchmark.items():
            bench_entries.sort(key=lambda e: e.composite_score, reverse=True)
            per_benchmark[dataset] = [
                LeaderboardEntry(
                    rank=i + 1,
                    model_name=e.model_name,
                    dataset_name=e.dataset_name,
                    accuracy=e.accuracy,
                    f1=e.f1,
                    avg_latency_ms=e.avg_latency_ms,
                    total_tokens=e.total_tokens,
                    estimated_cost_usd=e.estimated_cost_usd,
                    composite_score=e.composite_score,
                    metadata=e.metadata,
                )
                for i, e in enumerate(bench_entries)
            ]

        # ── Per-model ranking ─────────────────────────────────────
        model_scores: Dict[str, List[float]] = {}
        for entry in entries:
            model_scores.setdefault(entry.model_name, []).append(entry.composite_score)

        per_model: Dict[str, List[LeaderboardEntry]] = {}
        model_avg = {
            model: _safe_div(sum(scores), len(scores))
            for model, scores in model_scores.items()
        }
        for entry in entries:
            per_model.setdefault(entry.model_name, []).append(entry)

        # ── Overall ranking (by average composite) ────────────────
        overall_entries: List[LeaderboardEntry] = []
        sorted_models = sorted(model_avg.items(), key=lambda x: x[1], reverse=True)

        for rank, (model, avg_score) in enumerate(sorted_models, 1):
            model_entries = [e for e in entries if e.model_name == model]
            avg_acc = _safe_div(sum(e.accuracy for e in model_entries), len(model_entries))
            avg_f1 = _safe_div(sum(e.f1 for e in model_entries), len(model_entries))
            avg_lat = _safe_div(sum(e.avg_latency_ms for e in model_entries), len(model_entries))
            total_tok = sum(e.total_tokens for e in model_entries)
            total_cost = sum(e.estimated_cost_usd for e in model_entries)

            overall_entries.append(LeaderboardEntry(
                rank=rank,
                model_name=model,
                dataset_name="overall",
                accuracy=avg_acc,
                f1=avg_f1,
                avg_latency_ms=avg_lat,
                total_tokens=total_tok,
                estimated_cost_usd=total_cost,
                composite_score=avg_score,
                metadata={"n_benchmarks": len(model_entries)},
            ))

        logger.info(
            "Leaderboard: %d entries across %d models × %d datasets.",
            len(entries), len(model_avg), len(per_benchmark),
        )

        return Leaderboard(
            per_benchmark=per_benchmark,
            per_model=per_model,
            overall=overall_entries,
        )

    def _compute_composite(
        self,
        accuracy: float,
        f1: float,
        avg_latency_ms: float,
        total_tokens: int,
        cost_usd: float,
    ) -> float:
        """Weighted composite score.  Higher is better."""
        w = self._weights
        # Normalise latency and tokens to [0,1] range heuristically
        lat_norm = min(avg_latency_ms / 60_000, 1.0)  # 60s = max
        tok_norm = min(total_tokens / 1_000_000, 1.0)  # 1M = max
        cost_norm = min(cost_usd / 10.0, 1.0)  # $10 = max

        score = (
            w.get("accuracy", 0) * accuracy
            + w.get("f1", 0) * f1
            + w.get("latency_penalty", 0) * lat_norm
            + w.get("token_efficiency", 0) * tok_norm
            + w.get("cost_penalty", 0) * cost_norm
        )
        return max(0.0, score)
