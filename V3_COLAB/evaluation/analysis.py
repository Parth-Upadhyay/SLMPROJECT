"""
Error Analysis & Trace Analysis
=================================

Automatic error classification (10 categories) using keyword/pattern
matching on execution traces, plus trace-level analysis and storage
utilities.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from V3_COLAB.evaluation.types import ErrorCategory, ExecutionTrace, MetricResult

logger = logging.getLogger("EvalAnalysis")


# ============================================================================
# ERROR CLASSIFICATION PATTERNS
# ============================================================================

_ERROR_PATTERNS: Dict[ErrorCategory, List[str]] = {
    ErrorCategory.REASONING: [
        r"incorrect\s+reasoning",
        r"logic\s+error",
        r"invalid\s+conclusion",
        r"non[\s\-]?sequitur",
        r"faulty\s+premise",
        r"wrong\s+assumption",
        r"reasoning\s+fail",
    ],
    ErrorCategory.PLANNING: [
        r"plan\s+fail",
        r"strategy\s+error",
        r"goal\s+mis",
        r"sub[\s\-]?goal\s+fail",
        r"decomposition\s+error",
        r"planning\s+drift",
    ],
    ErrorCategory.CALCULATION: [
        r"arithmetic\s+error",
        r"calculation\s+error",
        r"math\s+error",
        r"numerical\s+error",
        r"wrong\s+answer",
        r"off[\s\-]?by[\s\-]?one",
        r"division\s+by\s+zero",
    ],
    ErrorCategory.HALLUCINATION: [
        r"hallucin",
        r"fabricat",
        r"made[\s\-]?up",
        r"non[\s\-]?exist",
        r"false\s+claim",
        r"invented\s+fact",
    ],
    ErrorCategory.RETRIEVAL: [
        r"retrieval\s+fail",
        r"no\s+results?\s+found",
        r"search\s+error",
        r"missing\s+context",
        r"retrieval\s+error",
    ],
    ErrorCategory.TOOL: [
        r"tool\s+(error|fail|crash)",
        r"function\s+call\s+fail",
        r"api\s+(error|fail|timeout)",
        r"tool\s+invocation\s+fail",
    ],
    ErrorCategory.LOOP: [
        r"infinite\s+loop",
        r"circular\s+reasoning",
        r"repeat",
        r"stuck\s+in\s+loop",
        r"no\s+progress",
        r"loop\s+detect",
    ],
    ErrorCategory.MEMORY: [
        r"memory\s+(error|fail|corrupt|overflow)",
        r"context\s+window\s+exceed",
        r"out\s+of\s+memory",
        r"memory\s+limit",
    ],
    ErrorCategory.CONTROLLER: [
        r"controller\s+(error|fail)",
        r"intervention\s+fail",
        r"rollback\s+fail",
        r"recovery\s+fail",
        r"orchestrat",
    ],
}


# ============================================================================
# ERROR CLASSIFIER
# ============================================================================

class ErrorClassifier:
    """Rule-based error classifier using regex pattern matching.

    Examines the prediction text, metadata, error_category field, and
    intervention/recovery events to assign an error category.
    """

    def __init__(
        self,
        patterns: Dict[ErrorCategory, List[str]] | None = None,
    ) -> None:
        self._patterns = patterns if patterns is not None else _ERROR_PATTERNS
        self._compiled: Dict[ErrorCategory, List[re.Pattern[str]]] = {
            cat: [re.compile(p, re.IGNORECASE) for p in pats]
            for cat, pats in self._patterns.items()
        }

    def classify(self, trace: ExecutionTrace) -> ErrorCategory:
        """Classify the error category of a single execution trace.

        Returns ``ErrorCategory.UNKNOWN`` if no pattern matches.
        """
        if trace.is_correct:
            return ErrorCategory.UNKNOWN  # Not an error

        # If pre-classified, trust it
        if trace.error_category:
            try:
                return ErrorCategory(trace.error_category)
            except ValueError:
                pass

        # Build text corpus from trace
        corpus = " ".join([
            trace.prediction,
            trace.final_outcome,
            str(trace.metadata),
            " ".join(str(ev) for ev in trace.interventions),
            " ".join(str(ev) for ev in trace.recovery_events),
        ]).lower()

        # Match against patterns — first match wins (priority order)
        category_scores: Counter[ErrorCategory] = Counter()
        for category, compiled_patterns in self._compiled.items():
            for pattern in compiled_patterns:
                matches = pattern.findall(corpus)
                category_scores[category] += len(matches)

        if category_scores:
            winner = category_scores.most_common(1)[0]
            if winner[1] > 0:
                return winner[0]

        return ErrorCategory.UNKNOWN

    def classify_batch(
        self,
        traces: Sequence[ExecutionTrace],
    ) -> Dict[ErrorCategory, List[ExecutionTrace]]:
        """Classify all traces and group them by error category."""
        groups: Dict[ErrorCategory, List[ExecutionTrace]] = {
            cat: [] for cat in ErrorCategory
        }
        for trace in traces:
            cat = self.classify(trace)
            groups[cat].append(trace)
        return groups


# ============================================================================
# ERROR ANALYSIS REPORT
# ============================================================================

@dataclass
class ErrorAnalysisReport:
    """Structured error analysis results."""
    total_traces: int
    total_errors: int
    category_counts: Dict[str, int]
    category_fractions: Dict[str, float]
    category_examples: Dict[str, List[str]]
    metrics: List[MetricResult]


class ErrorAnalyzer:
    """Produces a structured error analysis report."""

    def __init__(self, classifier: ErrorClassifier | None = None) -> None:
        self._classifier = classifier if classifier is not None else ErrorClassifier()

    def analyze(self, traces: Sequence[ExecutionTrace]) -> ErrorAnalysisReport:
        """Run full error analysis on a batch of traces."""
        now = time.time()
        n = len(traces)
        error_traces = [t for t in traces if not t.is_correct]
        grouped = self._classifier.classify_batch(error_traces)

        counts: Dict[str, int] = {}
        fractions: Dict[str, float] = {}
        examples: Dict[str, List[str]] = {}
        metrics: List[MetricResult] = []

        n_errors = len(error_traces)

        for cat in ErrorCategory:
            cat_traces = grouped[cat]
            counts[cat.value] = len(cat_traces)
            fractions[cat.value] = len(cat_traces) / n_errors if n_errors else 0.0
            examples[cat.value] = [
                t.query[:120] for t in cat_traces[:3]
            ]
            metrics.append(MetricResult(
                f"error_rate_{cat.value}",
                fractions[cat.value],
                metadata={"count": len(cat_traces)},
                timestamp=now,
            ))

        metrics.append(MetricResult("total_error_rate", n_errors / n if n else 0.0, timestamp=now))

        logger.info(
            "ErrorAnalysis: %d/%d errors. Top: %s",
            n_errors, n,
            sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3],
        )

        return ErrorAnalysisReport(
            total_traces=n,
            total_errors=n_errors,
            category_counts=counts,
            category_fractions=fractions,
            category_examples=examples,
            metrics=metrics,
        )


# ============================================================================
# TRACE ANALYSIS
# ============================================================================

@dataclass
class TraceAnalysis:
    """Analysis of a single execution trace for debugging and publication."""
    trace_id: str
    query: str
    ground_truth: str
    prediction: str
    is_correct: bool
    error_category: str
    num_checkpoints: int
    num_interventions: int
    num_recoveries: int
    total_latency_ms: float
    total_tokens: int
    final_outcome: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class TraceAnalyzer:
    """Produces per-trace analysis records."""

    def __init__(self, classifier: ErrorClassifier | None = None) -> None:
        self._classifier = classifier if classifier is not None else ErrorClassifier()

    def analyze(self, trace: ExecutionTrace) -> TraceAnalysis:
        """Analyze a single trace."""
        cat = self._classifier.classify(trace)
        return TraceAnalysis(
            trace_id=trace.trace_id,
            query=trace.query,
            ground_truth=trace.ground_truth,
            prediction=trace.prediction,
            is_correct=trace.is_correct,
            error_category=cat.value,
            num_checkpoints=len(trace.telemetry_history),
            num_interventions=len(trace.controller_decisions),
            num_recoveries=len(trace.recovery_events),
            total_latency_ms=trace.total_latency_ms,
            total_tokens=trace.total_tokens,
            final_outcome=trace.final_outcome,
        )

    def analyze_batch(
        self,
        traces: Sequence[ExecutionTrace],
    ) -> List[TraceAnalysis]:
        """Analyze all traces."""
        return [self.analyze(t) for t in traces]
