"""
Evaluation Framework Core Types
================================

Protocols, dataclasses, enums, and generic type aliases shared across every
module in the evaluation framework.

Design principles:
    * ``ExecutionTrace`` is the *single* primary input to all metric suites.
    * ``BenchmarkDataset`` and ``MetricSuite`` are Protocols — any conforming
      class is accepted without inheritance.
    * All dataclasses are plain Python 3.12+ — no third-party runtime deps.
    * Cost estimation uses an injectable ``TokenCostTable``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    runtime_checkable,
)

logger = logging.getLogger("EvalTypes")


# ============================================================================
# ENUMS
# ============================================================================

class ExportFormat(str, Enum):
    """Supported result export formats."""
    CSV = "csv"
    JSON = "json"
    MARKDOWN = "markdown"
    LATEX = "latex"


class ErrorCategory(str, Enum):
    """Automatic error classification categories."""
    REASONING = "reasoning"
    PLANNING = "planning"
    CALCULATION = "calculation"
    HALLUCINATION = "hallucination"
    RETRIEVAL = "retrieval"
    TOOL = "tool"
    LOOP = "loop"
    MEMORY = "memory"
    CONTROLLER = "controller"
    UNKNOWN = "unknown"


class AblationMode(str, Enum):
    """Ablation study modes."""
    PROGRESSIVE = "progressive"
    LEAVE_ONE_OUT = "leave_one_out"
    ESTIMATOR = "estimator"


class StabilityHorizon(int, Enum):
    """Supported long-running stability evaluation horizons."""
    CHECKPOINTS_20 = 20
    CHECKPOINTS_50 = 50
    CHECKPOINTS_100 = 100
    CHECKPOINTS_200 = 200


class ChartKind(str, Enum):
    """Kinds of visualization data the framework can generate."""
    ACCURACY_CURVE = "accuracy_curve"
    HEALTH_CURVE = "health_curve"
    STATE_TIMELINE = "state_timeline"
    ROC_CURVE = "roc_curve"
    PRECISION_RECALL_CURVE = "precision_recall_curve"
    CONFUSION_MATRIX = "confusion_matrix"
    TRANSITION_MATRIX = "transition_matrix"
    LATENCY_CURVE = "latency_curve"
    RECOVERY_CURVE = "recovery_curve"
    TOKEN_USAGE_CURVE = "token_usage_curve"
    INTERVENTION_TIMELINE = "intervention_timeline"


class SignificanceLevel(str, Enum):
    """Publication significance markers."""
    NOT_SIGNIFICANT = "ns"
    MARGINAL = "†"
    SIGNIFICANT = "*"
    VERY_SIGNIFICANT = "**"
    HIGHLY_SIGNIFICANT = "***"


# ============================================================================
# COST TABLE
# ============================================================================

@dataclass(frozen=True)
class ModelCostEntry:
    """Per-model cost specification.

    All costs are expressed in **USD per 1 million tokens**.
    ``context_window`` is the maximum number of tokens the model supports.

    For local / Ollama models the marginal API cost is $0; the electricity
    and hardware amortization costs can optionally be captured in
    ``local_cost_per_m_tokens``.
    """
    model_name: str
    provider: str
    input_cost_per_m_tokens: float
    output_cost_per_m_tokens: float
    context_window: int
    local_cost_per_m_tokens: float = 0.0

    @property
    def input_cost_per_token(self) -> float:
        """Cost in USD for a single input token."""
        return self.input_cost_per_m_tokens / 1_000_000

    @property
    def output_cost_per_token(self) -> float:
        """Cost in USD for a single output token."""
        return self.output_cost_per_m_tokens / 1_000_000


# ─── Default cost table pulled from public API pricing (Aug 2026) ───

DEFAULT_COST_TABLE: Dict[str, ModelCostEntry] = {
    # ── Ollama / Local SLMs (zero marginal API cost) ──────────────
    "qwen2.5:3b": ModelCostEntry(
        model_name="qwen2.5:3b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=32_768,
        local_cost_per_m_tokens=0.0,
    ),
    "qwen2.5:7b": ModelCostEntry(
        model_name="qwen2.5:7b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=131_072,
        local_cost_per_m_tokens=0.0,
    ),
    "qwen2.5:14b": ModelCostEntry(
        model_name="qwen2.5:14b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=131_072,
        local_cost_per_m_tokens=0.0,
    ),
    "qwen2.5:32b": ModelCostEntry(
        model_name="qwen2.5:32b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=131_072,
        local_cost_per_m_tokens=0.0,
    ),
    "phi4-mini:latest": ModelCostEntry(
        model_name="phi4-mini:latest",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=128_000,
        local_cost_per_m_tokens=0.0,
    ),
    "deepseek-r1:1.5b": ModelCostEntry(
        model_name="deepseek-r1:1.5b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=65_536,
        local_cost_per_m_tokens=0.0,
    ),
    "deepseek-r1:7b": ModelCostEntry(
        model_name="deepseek-r1:7b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=65_536,
        local_cost_per_m_tokens=0.0,
    ),
    "deepseek-r1:14b": ModelCostEntry(
        model_name="deepseek-r1:14b",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=65_536,
        local_cost_per_m_tokens=0.0,
    ),
    "nomic-embed-text:latest": ModelCostEntry(
        model_name="nomic-embed-text:latest",
        provider="ollama",
        input_cost_per_m_tokens=0.0,
        output_cost_per_m_tokens=0.0,
        context_window=8_192,
        local_cost_per_m_tokens=0.0,
    ),

    # ── OpenAI ────────────────────────────────────────────────────
    "gpt-4o": ModelCostEntry(
        model_name="gpt-4o",
        provider="openai",
        input_cost_per_m_tokens=2.50,
        output_cost_per_m_tokens=10.00,
        context_window=128_000,
    ),
    "gpt-4o-mini": ModelCostEntry(
        model_name="gpt-4o-mini",
        provider="openai",
        input_cost_per_m_tokens=0.15,
        output_cost_per_m_tokens=0.60,
        context_window=128_000,
    ),

    # ── Anthropic ─────────────────────────────────────────────────
    "claude-sonnet-5": ModelCostEntry(
        model_name="claude-sonnet-5",
        provider="anthropic",
        input_cost_per_m_tokens=2.00,
        output_cost_per_m_tokens=10.00,
        context_window=200_000,
    ),
    "claude-haiku-4.5": ModelCostEntry(
        model_name="claude-haiku-4.5",
        provider="anthropic",
        input_cost_per_m_tokens=1.00,
        output_cost_per_m_tokens=5.00,
        context_window=200_000,
    ),

    # ── Google (Gemini 3.x) ───────────────────────────────────────
    "gemini-3.6-flash": ModelCostEntry(
        model_name="gemini-3.6-flash",
        provider="google",
        input_cost_per_m_tokens=1.50,
        output_cost_per_m_tokens=7.50,
        context_window=1_000_000,
    ),
    "gemini-3.5-flash-lite": ModelCostEntry(
        model_name="gemini-3.5-flash-lite",
        provider="google",
        input_cost_per_m_tokens=0.30,
        output_cost_per_m_tokens=2.50,
        context_window=1_000_000,
    ),
    "gemini-3.1-pro": ModelCostEntry(
        model_name="gemini-3.1-pro",
        provider="google",
        input_cost_per_m_tokens=2.00,
        output_cost_per_m_tokens=12.00,
        context_window=1_000_000,
    ),

    # ── DeepSeek API (V4) ─────────────────────────────────────────
    "deepseek-v4-flash": ModelCostEntry(
        model_name="deepseek-v4-flash",
        provider="deepseek",
        input_cost_per_m_tokens=0.14,
        output_cost_per_m_tokens=0.28,
        context_window=131_072,
    ),
    "deepseek-v4-pro": ModelCostEntry(
        model_name="deepseek-v4-pro",
        provider="deepseek",
        input_cost_per_m_tokens=0.435,
        output_cost_per_m_tokens=0.87,
        context_window=131_072,
    ),

    # ── Microsoft Azure (Phi-4-mini serverless) ───────────────────
    "phi-4-mini": ModelCostEntry(
        model_name="phi-4-mini",
        provider="azure",
        input_cost_per_m_tokens=0.075,
        output_cost_per_m_tokens=0.30,
        context_window=128_000,
    ),

    # ── Alibaba DashScope (Qwen) ─────────────────────────────────
    "qwen2.5-7b-dashscope": ModelCostEntry(
        model_name="qwen2.5-7b-dashscope",
        provider="dashscope",
        input_cost_per_m_tokens=0.10,
        output_cost_per_m_tokens=0.30,
        context_window=131_072,
    ),
    "qwen2.5-32b-dashscope": ModelCostEntry(
        model_name="qwen2.5-32b-dashscope",
        provider="dashscope",
        input_cost_per_m_tokens=0.50,
        output_cost_per_m_tokens=1.50,
        context_window=131_072,
    ),
}


# ============================================================================
# CORE DATA CLASSES
# ============================================================================

@dataclass
class DatasetSample:
    """A single sample from a benchmark dataset.

    This is the evaluation-framework-side representation; it is
    intentionally decoupled from any inference-time data class.
    """
    sample_id: str
    query: str
    ground_truth: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    difficulty: str = "unknown"
    domain: str = "general"


@dataclass
class MetricResult:
    """Outcome of a single metric computation."""
    name: str
    value: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0


@dataclass
class TelemetrySnapshot:
    """Checkpoint-level telemetry record extracted from an ``ExecutionTrace``."""
    checkpoint_index: int
    reasoning_length: int = 0
    latency_ms: float = 0.0
    token_count: int = 0
    retrieval_count: int = 0
    tool_calls: int = 0
    entropy: float = 0.0
    semantic_similarity: float = 0.0
    loop_score: float = 0.0
    reasoning_depth: int = 0
    checkpoint_frequency: float = 0.0


@dataclass
class HealthSnapshot:
    """Checkpoint-level cognitive health record."""
    checkpoint_index: int
    health_score: float = 0.0
    dimensions: Dict[str, float] = field(default_factory=dict)
    timestamp: float = 0.0


@dataclass
class StateSnapshot:
    """Checkpoint-level hidden-state record (PCSE output)."""
    checkpoint_index: int
    predicted_state: str = ""
    ground_truth_state: str = ""
    state_probabilities: Dict[str, float] = field(default_factory=dict)
    failure_probability: float = 0.0
    confidence: float = 0.0
    timestamp: float = 0.0


@dataclass
class VerificationSnapshot:
    """Checkpoint-level runtime verification record."""
    checkpoint_index: int
    verified: bool = True
    violation_names: List[str] = field(default_factory=list)
    violation_severities: List[str] = field(default_factory=list)
    ground_truth_violations: List[str] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: float = 0.0


@dataclass
class ControllerSnapshot:
    """Checkpoint-level controller/intervention record."""
    checkpoint_index: int
    action: str = ""
    success: bool = True
    recovery_time_ms: float = 0.0
    cost: float = 0.0
    timestamp: float = 0.0


@dataclass
class FailurePredictionSnapshot:
    """Checkpoint-level failure prediction record."""
    checkpoint_index: int
    predicted_failure: bool = False
    actual_failure: bool = False
    prediction_confidence: float = 0.0
    lead_time_steps: int = 0
    timestamp: float = 0.0


@dataclass
class CouncilAgentTrace:
    """Per-agent trace within a council execution."""
    agent_name: str
    role: str
    response: str
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionTrace:
    """Primary input to all metric suites.

    Captures *everything* about a completed single-query execution:
    the final answer, all intermediate checkpoint histories, and all
    component-level metadata.  The evaluation framework never modifies
    traces — they are read-only inputs.
    """
    # ── Identity ──────────────────────────────────────────────────
    trace_id: str
    experiment_id: str
    dataset_name: str
    model_name: str
    framework_name: str

    # ── Query / Answer ────────────────────────────────────────────
    query: str
    ground_truth: str
    prediction: str

    # ── Timing ────────────────────────────────────────────────────
    total_latency_ms: float = 0.0
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0

    # ── Token usage ───────────────────────────────────────────────
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    # ── Resource usage ────────────────────────────────────────────
    memory_usage_bytes: int = 0
    peak_memory_bytes: int = 0

    # ── Council-specific ──────────────────────────────────────────
    council_agents: List[CouncilAgentTrace] = field(default_factory=list)
    council_agreement: bool = True

    # ── Checkpoint histories ──────────────────────────────────────
    telemetry_history: List[TelemetrySnapshot] = field(default_factory=list)
    health_history: List[HealthSnapshot] = field(default_factory=list)
    state_history: List[StateSnapshot] = field(default_factory=list)
    verification_history: List[VerificationSnapshot] = field(default_factory=list)
    controller_decisions: List[ControllerSnapshot] = field(default_factory=list)
    failure_predictions: List[FailurePredictionSnapshot] = field(default_factory=list)

    # ── Events ────────────────────────────────────────────────────
    interventions: List[Dict[str, Any]] = field(default_factory=list)
    recovery_events: List[Dict[str, Any]] = field(default_factory=list)

    # ── Outcome ───────────────────────────────────────────────────
    final_outcome: str = "unknown"
    is_correct: bool = False
    error_category: str = ""

    # ── Ablation tag ──────────────────────────────────────────────
    ablation_label: str = ""

    # ── Arbitrary metadata ────────────────────────────────────────
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================

@dataclass
class ExperimentConfig:
    """Complete specification for an evaluation experiment.

    Every parameter that can vary across runs is captured here so that
    the ``ReproducibilityRecord`` can snapshot the full config.
    """
    experiment_id: str
    dataset_names: List[str] = field(default_factory=list)
    model_names: List[str] = field(default_factory=list)
    framework_names: List[str] = field(default_factory=list)
    random_seeds: List[int] = field(default_factory=lambda: [42])
    ablation_mode: Optional[AblationMode] = None
    ablation_components: List[str] = field(default_factory=list)
    cost_table: Dict[str, ModelCostEntry] = field(default_factory=lambda: dict(DEFAULT_COST_TABLE))
    max_samples: Optional[int] = None
    parallel_workers: int = 1
    output_dir: str = "./evaluation_results"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def config_hash(self) -> str:
        """SHA-256 fingerprint of the configuration for reproducibility."""
        payload = json.dumps(
            {
                "experiment_id": self.experiment_id,
                "datasets": sorted(self.dataset_names),
                "models": sorted(self.model_names),
                "frameworks": sorted(self.framework_names),
                "seeds": sorted(self.random_seeds),
                "ablation_mode": self.ablation_mode.value if self.ablation_mode else None,
                "ablation_components": sorted(self.ablation_components),
                "max_samples": self.max_samples,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ============================================================================
# EXPERIMENT RESULT
# ============================================================================

@dataclass
class ExperimentResult:
    """Aggregated results for a single experiment run."""
    experiment_id: str
    config: ExperimentConfig
    traces: List[ExecutionTrace] = field(default_factory=list)
    metrics: List[MetricResult] = field(default_factory=list)
    per_dataset_metrics: Dict[str, List[MetricResult]] = field(default_factory=dict)
    per_model_metrics: Dict[str, List[MetricResult]] = field(default_factory=dict)
    statistical_results: Dict[str, Any] = field(default_factory=dict)
    ablation_results: Dict[str, Any] = field(default_factory=dict)
    error_analysis: Dict[str, Any] = field(default_factory=dict)
    leaderboard: Dict[str, Any] = field(default_factory=dict)
    reproducibility: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# VISUALIZATION DATA
# ============================================================================

@dataclass
class VisualizationData:
    """Structured chart data for external plotting tools."""
    chart_kind: ChartKind
    title: str
    x_label: str
    y_label: str
    x_values: List[Any] = field(default_factory=list)
    y_values: List[Any] = field(default_factory=list)
    series_labels: List[str] = field(default_factory=list)
    series_data: Dict[str, List[Any]] = field(default_factory=dict)
    annotations: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# PROTOCOLS
# ============================================================================

@runtime_checkable
class MetricSuite(Protocol):
    """Protocol for a set of related metrics computed over execution traces."""

    @property
    def name(self) -> str:
        """Human-readable name of the metric suite."""
        ...

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        """Compute all metrics in this suite from the given traces."""
        ...


@runtime_checkable
class BenchmarkDatasetProtocol(Protocol):
    """Protocol for benchmark dataset adapters."""

    @property
    def dataset_name(self) -> str:
        """Canonical name of this dataset."""
        ...

    def load(self, data_dir: str | None = None) -> None:
        """Load dataset from disk or download."""
        ...

    def sample(self, n: int, seed: int = 42) -> List[DatasetSample]:
        """Deterministically sample ``n`` items."""
        ...

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        """Return ``True`` when the prediction matches the ground truth."""
        ...

    def ground_truth(self, sample_id: str) -> str:
        """Return the ground truth answer for a sample."""
        ...

    def metadata(self) -> Dict[str, Any]:
        """Return dataset-level metadata."""
        ...


@runtime_checkable
class FrameworkAdapter(Protocol):
    """Protocol for adapters that extract ``ExecutionTrace`` from framework output."""

    @property
    def framework_name(self) -> str:
        """Canonical framework name."""
        ...

    def extract_traces(
        self,
        raw_results: List[Dict[str, Any]],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
    ) -> List[ExecutionTrace]:
        """Convert framework-specific raw outputs to ``ExecutionTrace`` objects."""
        ...


# ============================================================================
# GENERIC TYPE VARS
# ============================================================================

MetricT = TypeVar("MetricT", bound=MetricSuite)
DatasetT = TypeVar("DatasetT", bound=BenchmarkDatasetProtocol)
AdapterT = TypeVar("AdapterT", bound=FrameworkAdapter)
