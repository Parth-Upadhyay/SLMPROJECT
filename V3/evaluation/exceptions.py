"""
Evaluation Framework Exception Hierarchy
==========================================

All exceptions raised by the V3 evaluation framework. Each exception carries
a structured ``details`` dict for programmatic inspection in addition to the
human-readable message.

Design rationale:
    * Single inheritance chain rooted at ``EvaluationError`` so callers can
      catch broad or narrow as needed.
    * Every leaf exception maps 1-to-1 with a distinct failure domain
      (dataset I/O, metric computation, export serialization, …).
    * ``details`` dict is always available — never ``None``.
"""

from __future__ import annotations

from typing import Any, Dict


class EvaluationError(Exception):
    """Root exception for all evaluation framework operations.

    Parameters
    ----------
    message : str
        Human-readable description of the error.
    details : dict, optional
        Structured context useful for logging / debugging.
    """

    def __init__(self, message: str, details: Dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: Dict[str, Any] = details or {}


class BenchmarkError(EvaluationError):
    """Raised when a benchmark-level operation fails (e.g. full suite run)."""


class DatasetError(EvaluationError):
    """Raised when dataset loading, sampling, or ground-truth extraction fails."""


class MetricError(EvaluationError):
    """Raised when metric computation encounters invalid data or numerical issues."""


class ExperimentError(EvaluationError):
    """Raised when an experiment configuration or lifecycle operation fails."""


class ExportError(EvaluationError):
    """Raised when result serialization to CSV / JSON / Markdown / LaTeX fails."""


class StatisticsError(EvaluationError):
    """Raised when statistical testing encounters insufficient data or numerical issues."""


class AblationError(EvaluationError):
    """Raised when ablation study configuration or execution fails."""


class AdapterError(EvaluationError):
    """Raised when a framework adapter fails to extract execution traces."""


class VisualizationError(EvaluationError):
    """Raised when structured visualization data generation fails."""


class ReproducibilityError(EvaluationError):
    """Raised when reproducibility metadata capture fails."""
