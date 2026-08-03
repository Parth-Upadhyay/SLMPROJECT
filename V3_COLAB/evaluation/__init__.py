"""
V3 Evaluation Framework
========================

Research-grade post-hoc evaluation framework for heterogeneous SLM
multi-agent council architectures.

Public API::

    from V3_COLAB.evaluation import EvaluationFramework, ExperimentConfig

    config = ExperimentConfig(experiment_id="exp_001", ...)
    framework = EvaluationFramework(config)

    result = await framework.run_dataset(...)
    await framework.export(result, ExportFormat.LATEX)
    leaderboard = await framework.leaderboard()
"""

from __future__ import annotations

# ── Core types ────────────────────────────────────────────────────
from V3_COLAB.evaluation.types import (
    AblationMode,
    ChartKind,
    CouncilAgentTrace,
    ControllerSnapshot,
    DatasetSample,
    DEFAULT_COST_TABLE,
    ErrorCategory,
    ExecutionTrace,
    ExperimentConfig,
    ExperimentResult,
    ExportFormat,
    FailurePredictionSnapshot,
    HealthSnapshot,
    MetricResult,
    MetricSuite,
    ModelCostEntry,
    SignificanceLevel,
    StabilityHorizon,
    StateSnapshot,
    TelemetrySnapshot,
    VerificationSnapshot,
    VisualizationData,
)

# ── Exceptions ────────────────────────────────────────────────────
from V3_COLAB.evaluation.exceptions import (
    AblationError,
    AdapterError,
    BenchmarkError,
    DatasetError,
    EvaluationError,
    ExperimentError,
    ExportError,
    MetricError,
    ReproducibilityError,
    StatisticsError,
    VisualizationError,
)

# ── Datasets ──────────────────────────────────────────────────────
from V3_COLAB.evaluation.datasets import (
    BenchmarkDataset,
    DATASET_REGISTRY,
    GPQADataset,
    GSM8KDataset,
    HotpotQADataset,
    MATH500Dataset,
    get_dataset,
)

# ── Metrics ───────────────────────────────────────────────────────
from V3_COLAB.evaluation.metrics import (
    ALL_METRIC_SUITES,
    compute_all_metrics,
    CouncilMetrics,
    ControllerMetrics,
    FailurePredictionMetrics,
    HealthMetrics,
    PCSEMetrics,
    StabilityMetrics,
    StandardMetrics,
    TelemetryMetrics,
    VerifierMetrics,
)

# ── Statistics ────────────────────────────────────────────────────
from V3_COLAB.evaluation.statistics import (
    BootstrapResult,
    DescriptiveStats,
    HypothesisTestResult,
    StatisticalComparison,
    aggregate_across_seeds,
    bootstrap_ci,
    cliffs_delta,
    cohens_d,
    compare_conditions,
    compute_descriptive,
    paired_t_test,
    wilcoxon_signed_rank,
)

# ── Ablation ──────────────────────────────────────────────────────
from V3_COLAB.evaluation.ablation import (
    AblationEngine,
    AblationResult,
    ContributionRow,
    LEAVE_ONE_OUT_COMPONENTS,
    PROGRESSIVE_STAGES,
)

# ── Analysis ──────────────────────────────────────────────────────
from V3_COLAB.evaluation.analysis import (
    ErrorAnalysisReport,
    ErrorAnalyzer,
    ErrorClassifier,
    TraceAnalysis,
    TraceAnalyzer,
)

# ── Export ─────────────────────────────────────────────────────────
from V3_COLAB.evaluation.export import ResultExporter

# ── Leaderboard ───────────────────────────────────────────────────
from V3_COLAB.evaluation.leaderboard import (
    Leaderboard,
    LeaderboardEntry,
    LeaderboardGenerator,
)

# ── Visualization ─────────────────────────────────────────────────
from V3_COLAB.evaluation.visualization import VisualizationGenerator

# ── Reproducibility ───────────────────────────────────────────────
from V3_COLAB.evaluation.reproducibility import (
    ReproducibilityCapture,
    ReproducibilityRecord,
)

# ── Adapters ──────────────────────────────────────────────────────
from V3_COLAB.evaluation.adapters import (
    ADAPTER_REGISTRY,
    AutoGenAdapter,
    BaseAdapter,
    CouncilV2Adapter,
    CouncilV3Adapter,
    CrewAIAdapter,
    LangGraphAdapter,
    SingleSLMAdapter,
    get_adapter,
)

# ── Framework (top-level orchestrator) ────────────────────────────
from V3_COLAB.evaluation.framework import EvaluationFramework

__all__ = [
    # Framework
    "EvaluationFramework",
    # Config & Results
    "ExperimentConfig",
    "ExperimentResult",
    "ExecutionTrace",
    "MetricResult",
    "DatasetSample",
    "VisualizationData",
    # Cost
    "ModelCostEntry",
    "DEFAULT_COST_TABLE",
    # Enums
    "AblationMode",
    "ChartKind",
    "ErrorCategory",
    "ExportFormat",
    "SignificanceLevel",
    "StabilityHorizon",
    # Snapshots
    "CouncilAgentTrace",
    "ControllerSnapshot",
    "FailurePredictionSnapshot",
    "HealthSnapshot",
    "StateSnapshot",
    "TelemetrySnapshot",
    "VerificationSnapshot",
    # Protocols
    "MetricSuite",
    # Exceptions
    "EvaluationError",
    "BenchmarkError",
    "DatasetError",
    "MetricError",
    "ExperimentError",
    "ExportError",
    "StatisticsError",
    "AblationError",
    "AdapterError",
    "VisualizationError",
    "ReproducibilityError",
    # Datasets
    "BenchmarkDataset",
    "GSM8KDataset",
    "HotpotQADataset",
    "MATH500Dataset",
    "GPQADataset",
    "DATASET_REGISTRY",
    "get_dataset",
    # Metrics
    "ALL_METRIC_SUITES",
    "compute_all_metrics",
    "StandardMetrics",
    "CouncilMetrics",
    "TelemetryMetrics",
    "HealthMetrics",
    "PCSEMetrics",
    "FailurePredictionMetrics",
    "VerifierMetrics",
    "ControllerMetrics",
    "StabilityMetrics",
    # Statistics
    "DescriptiveStats",
    "BootstrapResult",
    "HypothesisTestResult",
    "StatisticalComparison",
    "compute_descriptive",
    "bootstrap_ci",
    "paired_t_test",
    "wilcoxon_signed_rank",
    "cohens_d",
    "cliffs_delta",
    "compare_conditions",
    "aggregate_across_seeds",
    # Ablation
    "AblationEngine",
    "AblationResult",
    "ContributionRow",
    "PROGRESSIVE_STAGES",
    "LEAVE_ONE_OUT_COMPONENTS",
    # Analysis
    "ErrorClassifier",
    "ErrorAnalyzer",
    "ErrorAnalysisReport",
    "TraceAnalyzer",
    "TraceAnalysis",
    # Export
    "ResultExporter",
    # Leaderboard
    "LeaderboardGenerator",
    "Leaderboard",
    "LeaderboardEntry",
    # Visualization
    "VisualizationGenerator",
    # Reproducibility
    "ReproducibilityCapture",
    "ReproducibilityRecord",
    # Adapters
    "BaseAdapter",
    "SingleSLMAdapter",
    "CouncilV2Adapter",
    "CouncilV3Adapter",
    "AutoGenAdapter",
    "CrewAIAdapter",
    "LangGraphAdapter",
    "ADAPTER_REGISTRY",
    "get_adapter",
]
