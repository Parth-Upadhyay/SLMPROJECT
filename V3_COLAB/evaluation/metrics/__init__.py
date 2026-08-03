"""
Metrics Package
================

Re-exports all metric suites and provides a convenience registry.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Type

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult, MetricSuite

from V3_COLAB.evaluation.metrics.standard import StandardMetrics
from V3_COLAB.evaluation.metrics.council import CouncilMetrics
from V3_COLAB.evaluation.metrics.telemetry import TelemetryMetrics
from V3_COLAB.evaluation.metrics.health import HealthMetrics
from V3_COLAB.evaluation.metrics.pcse import PCSEMetrics
from V3_COLAB.evaluation.metrics.failure import FailurePredictionMetrics
from V3_COLAB.evaluation.metrics.verifier import VerifierMetrics
from V3_COLAB.evaluation.metrics.controller import ControllerMetrics
from V3_COLAB.evaluation.metrics.stability import StabilityMetrics

__all__ = [
    "StandardMetrics",
    "CouncilMetrics",
    "TelemetryMetrics",
    "HealthMetrics",
    "PCSEMetrics",
    "FailurePredictionMetrics",
    "VerifierMetrics",
    "ControllerMetrics",
    "StabilityMetrics",
    "ALL_METRIC_SUITES",
    "compute_all_metrics",
]

ALL_METRIC_SUITES: List[MetricSuite] = [
    StandardMetrics(),
    CouncilMetrics(),
    TelemetryMetrics(),
    HealthMetrics(),
    PCSEMetrics(),
    FailurePredictionMetrics(),
    VerifierMetrics(),
    ControllerMetrics(),
    StabilityMetrics(),
]


def compute_all_metrics(
    traces: Sequence[ExecutionTrace],
    suites: Sequence[MetricSuite] | None = None,
) -> List[MetricResult]:
    """Run every metric suite and return the concatenated results.

    Parameters
    ----------
    traces : Sequence[ExecutionTrace]
        Completed execution traces to evaluate.
    suites : Sequence[MetricSuite] | None
        Metric suites to run.  Defaults to ``ALL_METRIC_SUITES``.

    Returns
    -------
    List[MetricResult]
        Flat list of all computed metric results.
    """
    active_suites = suites if suites is not None else ALL_METRIC_SUITES
    results: List[MetricResult] = []
    for suite in active_suites:
        results.extend(suite.compute(traces))
    return results
