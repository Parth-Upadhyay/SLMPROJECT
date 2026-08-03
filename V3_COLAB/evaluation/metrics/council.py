"""
Council-Specific Metrics
=========================

Metrics that evaluate the multi-agent council interaction quality:
executor accuracy, skeptic accuracy, strategist quality, synthesizer
improvement, council agreement / disagreement, majority agreement,
conflict resolution rate, and agent contribution score.
"""

from __future__ import annotations

import logging
import re
import string
import time
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.exceptions import MetricError
from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Council")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    exclude = set(string.punctuation)
    return "".join(ch for ch in text if ch not in exclude).strip()


class CouncilMetrics:
    """Council-specific evaluation suite.

    Only traces that contain ``council_agents`` data contribute to
    council metrics; single-agent traces are silently skipped.
    """

    @property
    def name(self) -> str:
        return "council"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        council_traces = [t for t in traces if t.council_agents]
        if not council_traces:
            logger.info("No council traces found; council metrics skipped.")
            return results

        n = len(council_traces)

        # ── Per-role accuracy ─────────────────────────────────────
        executor_correct = 0
        skeptic_correct = 0
        strategist_quality_scores: List[float] = []
        synthesizer_improvements: List[float] = []

        for trace in council_traces:
            gt_norm = _normalize(trace.ground_truth)
            for agent in trace.council_agents:
                resp_norm = _normalize(agent.response)
                if agent.role.lower() == "executor":
                    if resp_norm == gt_norm or gt_norm in resp_norm:
                        executor_correct += 1
                elif agent.role.lower() == "skeptic":
                    if resp_norm == gt_norm or gt_norm in resp_norm:
                        skeptic_correct += 1
                elif agent.role.lower() == "strategist":
                    quality = agent.metadata.get("quality_score", 0.0)
                    strategist_quality_scores.append(float(quality))

            # Synthesizer improvement: final answer correct but executor alone was not
            executor_agents = [a for a in trace.council_agents if a.role.lower() == "executor"]
            if executor_agents:
                executor_resp = _normalize(executor_agents[0].response)
                executor_alone_correct = executor_resp == gt_norm or gt_norm in executor_resp
                final_correct = trace.is_correct
                if final_correct and not executor_alone_correct:
                    synthesizer_improvements.append(1.0)
                elif final_correct and executor_alone_correct:
                    synthesizer_improvements.append(0.0)
                else:
                    synthesizer_improvements.append(-1.0 if executor_alone_correct else 0.0)

        executor_count = sum(
            1 for t in council_traces
            for a in t.council_agents if a.role.lower() == "executor"
        )
        skeptic_count = sum(
            1 for t in council_traces
            for a in t.council_agents if a.role.lower() == "skeptic"
        )

        results.append(MetricResult("executor_accuracy", _safe_div(executor_correct, executor_count), timestamp=now))
        results.append(MetricResult("skeptic_accuracy", _safe_div(skeptic_correct, skeptic_count), timestamp=now))
        results.append(MetricResult(
            "strategist_quality",
            _safe_div(sum(strategist_quality_scores), len(strategist_quality_scores))
            if strategist_quality_scores else 0.0,
            timestamp=now,
        ))
        results.append(MetricResult(
            "synthesizer_improvement",
            _safe_div(sum(1.0 for s in synthesizer_improvements if s > 0), n),
            timestamp=now,
        ))

        # ── Agreement / Disagreement ─────────────────────────────
        agreement_count = 0
        disagreement_count = 0
        majority_agreement_count = 0
        conflict_resolved_count = 0

        for trace in council_traces:
            responses = [_normalize(a.response) for a in trace.council_agents]
            unique = set(responses)
            if len(unique) == 1:
                agreement_count += 1
                majority_agreement_count += 1
            else:
                disagreement_count += 1
                # Majority: >50% of agents agree
                from collections import Counter
                counter = Counter(responses)
                most_common_count = counter.most_common(1)[0][1]
                if most_common_count > len(responses) / 2:
                    majority_agreement_count += 1
                # Conflict resolved: disagreement but final answer is correct
                if trace.is_correct:
                    conflict_resolved_count += 1

        results.append(MetricResult("council_agreement", _safe_div(agreement_count, n), timestamp=now))
        results.append(MetricResult("council_disagreement", _safe_div(disagreement_count, n), timestamp=now))
        results.append(MetricResult("majority_agreement", _safe_div(majority_agreement_count, n), timestamp=now))
        results.append(MetricResult(
            "conflict_resolution_rate",
            _safe_div(conflict_resolved_count, disagreement_count),
            timestamp=now,
        ))

        # ── Agent Contribution Score ──────────────────────────────
        role_contribution: Dict[str, float] = {}
        role_counts: Dict[str, int] = {}
        for trace in council_traces:
            gt_norm = _normalize(trace.ground_truth)
            for agent in trace.council_agents:
                role = agent.role.lower()
                role_counts[role] = role_counts.get(role, 0) + 1
                resp_norm = _normalize(agent.response)
                if gt_norm in resp_norm or resp_norm == gt_norm:
                    role_contribution[role] = role_contribution.get(role, 0.0) + 1.0

        for role, count in role_counts.items():
            score = _safe_div(role_contribution.get(role, 0.0), count)
            results.append(MetricResult(
                f"agent_contribution_{role}",
                score,
                metadata={"role": role, "count": count},
                timestamp=now,
            ))

        logger.info(
            "CouncilMetrics: agreement=%.4f, conflict_resolution=%.4f",
            _safe_div(agreement_count, n),
            _safe_div(conflict_resolved_count, disagreement_count),
        )
        return results
