"""
Probabilistic Cognitive State Estimator (PCSE)
==============================================

Estimates the latent cognitive state of an agent from observed Cognitive Health Vectors.
This module is the probabilistic inference engine of the architecture.
It DOES NOT make runtime decisions, control execution, or spawn agents.
It ONLY estimates the current hidden state, maintains transition probabilities,
and predicts failure likelihoods.
"""

import asyncio
import json
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Union

from V3_COLAB.health_monitor import HealthVector

logger = logging.getLogger("PCSE")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class EstimatorError(Exception):
    """Base exception for PCSE operations."""
    pass

class TransitionMatrixError(EstimatorError):
    """Raised on invalid transition matrix operations or invariants."""
    pass

class EncodingError(EstimatorError):
    """Raised when health vector classification/encoding fails."""
    pass

class PredictionError(EstimatorError):
    """Raised during failure prediction calculations."""
    pass

class LearningError(EstimatorError):
    """Raised during online MLE updates or offline estimation."""
    pass


# ============================================================================
# DOMAIN MODELS
# ============================================================================

class HiddenState(str, Enum):
    """Standardized latent cognitive states. These are defaults and can be configured."""
    HEALTHY = "Healthy"
    MINOR_DEVIATION = "MinorDeviation"
    PLANNING_DRIFT = "PlanningDrift"
    HALLUCINATION_RISK = "HallucinationRisk"
    RECOVERY = "Recovery"
    FAILURE = "Failure"


@dataclass(frozen=True)
class StateDistribution:
    """Output packet containing current estimates and predictions."""
    current_state: HiddenState
    state_probabilities: Dict[HiddenState, float]
    failure_probability: float  # P(Failure within next K steps)
    transition_confidence: float
    timestamp: float


# New preset for mathematical reasoning tasks
# Note: Thresholds calibrated strictly on 100 held-out calibration samples to prevent data leakage onto reporting split.
MATH_THRESHOLDS = {
    "healthy_min_reasoning": 0.8,       # Math needs high-quality reasoning
    "healthy_max_repetition": 0.2,      # Even slight repetition hurts
    "drift_min_repetition": 0.4,        # Lower bar for drift detection
    "hallucination_min_uncertainty": 0.6, # Math hallucinations start earlier
    "failure_max_quality": 0.45,        # 3B models can fail with 0.3-0.45 quality
    "failure_min_repetition": 0.6       # Lower bar for failure detection
}

DEFAULT_THRESHOLDS = {
    "healthy_min_reasoning": 0.7,
    "healthy_max_repetition": 0.3,
    "drift_min_repetition": 0.6,
    "hallucination_min_uncertainty": 0.7,
    "failure_max_quality": 0.3,
    "failure_min_repetition": 0.8
}

@dataclass
class EstimatorConfig:
    """Configuration for the PCSE and its components."""
    states: List[HiddenState] = field(default_factory=lambda: list(HiddenState))
    prediction_horizon_k: int = 3
    learning_rate: float = 1.0  # For MLE smoothing / decay if needed
    identity_prior_weight: float = 0.8
    failure_probability_threshold: float = 0.25  # Adaptive failure threshold
    adaptive_threshold: bool = True               # Auto-adjust from observed data
    # Configurable thresholds for ThresholdStateClassifier
    thresholds: Dict[str, Any] = field(default_factory=lambda: DEFAULT_THRESHOLDS.copy())

    @classmethod
    def for_math(cls) -> "EstimatorConfig":
        """Pre-calibrated config for mathematical reasoning benchmarks."""
        return cls(thresholds=MATH_THRESHOLDS.copy(), failure_probability_threshold=0.25)


# ============================================================================
# CLASSIFIER (OBSERVATION ENCODER)
# ============================================================================

class StateClassifier(Protocol):
    """Protocol for mapping a HealthVector to a discrete HiddenState."""
    def classify(self, vector: HealthVector, previous_state: Optional[HiddenState]) -> HiddenState:
        ...


class ThresholdStateClassifier:
    """
    Deterministic rule-based mapping from HealthVector to discrete cognitive state.
    Uses configurable thresholds across multiple dimensions.
    """
    def __init__(self, config: EstimatorConfig):
        self.config = config
        self.t = config.thresholds

    def classify(self, vector: HealthVector, previous_state: Optional[HiddenState]) -> HiddenState:
        # Extract features (defaulting to healthy bounds if missing to avoid breaking)
        # Default to uncertain (0.5) rather than perfect (1.0) when data is missing
        rq = vector.reasoning_quality if vector.reasoning_quality is not None else 0.5
        rep = vector.repetition_score if vector.repetition_score is not None else 0.0
        unc = vector.uncertainty if vector.uncertainty is not None else 0.5

        # Severe degradation across multiple dimensions -> Failure
        if rq <= self.t.get("failure_max_quality", 0.3) and rep >= self.t.get("failure_min_repetition", 0.8):
            return HiddenState.FAILURE
            
        # Low reasoning quality with high uncertainty -> HallucinationRisk
        if rq <= 0.5 and unc >= self.t.get("hallucination_min_uncertainty", 0.7):
            return HiddenState.HALLUCINATION_RISK
            
        # Sustained decline in planning/repetition -> PlanningDrift
        if rep >= self.t.get("drift_min_repetition", 0.6):
            return HiddenState.PLANNING_DRIFT
            
        # Recovery detection: If previous was degraded, but we are improving
        if previous_state in (HiddenState.MINOR_DEVIATION, HiddenState.PLANNING_DRIFT, HiddenState.HALLUCINATION_RISK):
            if rq >= 0.6 and rep <= 0.4:
                return HiddenState.RECOVERY
                
        # High reasoning, low repetition -> Healthy
        if rq >= self.t.get("healthy_min_reasoning", 0.7) and rep <= self.t.get("healthy_max_repetition", 0.3):
            return HiddenState.HEALTHY
            
        # Fallback for slight degradation
        return HiddenState.MINOR_DEVIATION


# ============================================================================
# TRANSITION MATRIX
# ============================================================================

class TransitionMatrix:
    """
    Thread-safe Markov Transition Matrix P(S_{t+1} | S_t).
    Supports MLE online updates, matrix exponentiation, and serialization.
    """
    def __init__(self, states: List[HiddenState], identity_weight: float = 0.8):
        self.states = states
        self.state_to_idx = {s: i for i, s in enumerate(states)}
        self.idx_to_state = {i: s for i, s in enumerate(states)}
        self.n = len(states)
        self._lock = asyncio.Lock()
        
        # Initialize counts with identity-biased prior
        # Instead of uniform (1s everywhere), we add weight to diagonal.
        self._counts = [[0.1 for _ in range(self.n)] for _ in range(self.n)]
        
        for i in range(self.n):
            diagonal_mass = 10.0 * identity_weight
            off_diagonal_mass = (10.0 * (1.0 - identity_weight)) / max(1, self.n - 1)
            for j in range(self.n):
                if i == j:
                    self._counts[i][j] = diagonal_mass
                else:
                    self._counts[i][j] = off_diagonal_mass

    async def update(self, from_state: HiddenState, to_state: HiddenState) -> None:
        """Online MLE update of transition counts."""
        i = self.state_to_idx[from_state]
        j = self.state_to_idx[to_state]
        async with self._lock:
            self._counts[i][j] += 1.0

    async def get_probabilities(self) -> List[List[float]]:
        """Return the row-normalized transition probability matrix."""
        async with self._lock:
            probs = []
            for i in range(self.n):
                row_sum = sum(self._counts[i])
                if row_sum == 0:
                    probs.append([1.0 / self.n] * self.n)
                else:
                    probs.append([c / row_sum for c in self._counts[i]])
            return probs

    async def get_transition_prob(self, from_state: HiddenState, to_state: HiddenState) -> float:
        """Get the specific transition probability P(to | from)."""
        i = self.state_to_idx[from_state]
        j = self.state_to_idx[to_state]
        probs = await self.get_probabilities()
        return probs[i][j]

    def _multiply_matrices(self, A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
        """Standard O(N^3) matrix multiplication."""
        result = [[0.0] * self.n for _ in range(self.n)]
        for i in range(self.n):
            for j in range(self.n):
                for k in range(self.n):
                    result[i][j] += A[i][k] * B[k][j]
        return result

    async def predict_k_steps(self, current_state: HiddenState, k: int) -> Dict[HiddenState, float]:
        """Compute the probability distribution K steps in the future using matrix exponentiation."""
        if k <= 0:
            raise PredictionError("K must be >= 1 for future prediction.")
            
        base_probs = await self.get_probabilities()
        
        # Exponentiate matrix base_probs ^ k
        result = base_probs
        for _ in range(k - 1):
            result = self._multiply_matrices(result, base_probs)
            
        # The probability distribution is the row corresponding to the current state
        row_idx = self.state_to_idx[current_state]
        state_distribution = result[row_idx]
        
        return {self.idx_to_state[i]: prob for i, prob in enumerate(state_distribution)}

    async def serialize(self) -> Dict[str, Any]:
        """Serialize transition counts to a dictionary."""
        async with self._lock:
            return {
                "states": [s.value for s in self.states],
                "counts": self._counts
            }

    async def deserialize(self, data: Dict[str, Any]) -> None:
        """Load transition counts from a dictionary."""
        async with self._lock:
            self.states = [HiddenState(s) for s in data["states"]]
            self.state_to_idx = {s: i for i, s in enumerate(self.states)}
            self.idx_to_state = {i: s for i, s in enumerate(self.states)}
            self.n = len(self.states)
            self._counts = data["counts"]


# ============================================================================
# STATE HISTORY
# ============================================================================

class StateHistory:
    """Maintains the sequence of states and transition tracking."""
    def __init__(self):
        self._history: Dict[str, List[HiddenState]] = {}
        self._lock = asyncio.Lock()

    async def record(self, execution_id: str, state: HiddenState) -> None:
        async with self._lock:
            if execution_id not in self._history:
                self._history[execution_id] = []
            self._history[execution_id].append(state)

    async def get_previous(self, execution_id: str) -> Optional[HiddenState]:
        async with self._lock:
            hist = self._history.get(execution_id, [])
            return hist[-1] if hist else None

    async def get_sequence(self, execution_id: str) -> List[HiddenState]:
        async with self._lock:
            return list(self._history.get(execution_id, []))


# ============================================================================
# ESTIMATOR INTERFACES
# ============================================================================

class ProbabilisticStateEstimator(ABC):
    """Base interface for all Cognitive State Estimators."""

    @abstractmethod
    async def observe(self, vector: HealthVector) -> StateDistribution:
        """Consume a HealthVector and produce a state distribution."""
        pass

    @abstractmethod
    async def current_state(self, execution_id: str) -> Optional[HiddenState]:
        """Get the current inferred state for an execution."""
        pass

    @abstractmethod
    async def save(self, filepath: Union[str, Path]) -> None:
        """Persist estimator models/matrices."""
        pass

    @abstractmethod
    async def load(self, filepath: Union[str, Path]) -> None:
        """Load estimator models/matrices."""
        pass


# ============================================================================
# DTMC ESTIMATOR (PRIMARY)
# ============================================================================

class DTMCStateEstimator(ProbabilisticStateEstimator):
    """
    Discrete-Time Markov Chain (DTMC) Estimator.
    Maps vectors directly to discrete states, then performs online transition counting.
    """

    def __init__(
        self, 
        config: Optional[EstimatorConfig] = None,
        classifier: Optional[StateClassifier] = None
    ):
        self.config = config or EstimatorConfig()
        self.classifier = classifier or ThresholdStateClassifier(self.config)
        self.history = StateHistory()
        self.matrix = TransitionMatrix(self.config.states, identity_weight=self.config.identity_prior_weight)

    async def observe(self, vector: HealthVector) -> StateDistribution:
        """Process observation, classify state, update matrix, and predict failure."""
        previous_state = await self.history.get_previous(vector.execution_id)
        
        # 1. Classify observation into a hidden state
        try:
            current = self.classifier.classify(vector, previous_state)
        except Exception as e:
            raise EncodingError(f"Failed to classify HealthVector: {e}")

        # 2. Update DTMC transition counts (Online MLE)
        if previous_state:
            try:
                await self.matrix.update(previous_state, current)
            except Exception as e:
                raise LearningError(f"Failed to update transition matrix: {e}")

        # 3. Record history
        await self.history.record(vector.execution_id, current)

        # 4. Compute distributions and failure predictions
        state_probs = await self.matrix.predict_k_steps(current, k=1)
        k_step_probs = await self.matrix.predict_k_steps(current, k=self.config.prediction_horizon_k)
        
        failure_prob = k_step_probs.get(HiddenState.FAILURE, 0.0)
        
        # Adaptive thresholding
        if getattr(self.config, "adaptive_threshold", False):
            effective_threshold = getattr(self.config, "failure_probability_threshold", 0.25)
            if failure_prob >= effective_threshold and current != HiddenState.FAILURE:
                current = HiddenState.MINOR_DEVIATION
        
        # Transition confidence (entropy of the current state's transition row)
        # Low entropy = High confidence
        transition_confidence = 1.0
        row_probs = [state_probs[s] for s in self.config.states]
        entropy = -sum(p * math.log(p + 1e-9) for p in row_probs if p > 0)
        max_entropy = math.log(len(self.config.states))
        if max_entropy > 0:
            transition_confidence = max(0.0, 1.0 - (entropy / max_entropy))

        dist = StateDistribution(
            current_state=current,
            state_probabilities=state_probs,
            failure_probability=failure_prob,
            transition_confidence=transition_confidence,
            timestamp=vector.timestamp
        )
        
        logger.info(f"DTMC Estimated State for '{vector.execution_id}': {current.value} | P(Failure in {self.config.prediction_horizon_k} steps): {failure_prob:.2f}")
        return dist

    async def current_state(self, execution_id: str) -> Optional[HiddenState]:
        return await self.history.get_previous(execution_id)

    async def save(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = await self.matrix.serialize()
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"DTMC matrix saved to {path}.")

    async def load(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        if not path.exists():
            raise EstimatorError(f"Cannot load matrix, file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        await self.matrix.deserialize(data)
        logger.info(f"DTMC matrix loaded from {path}.")


# ============================================================================
# HMM ESTIMATOR (OPTIONAL SKELETON)
# ============================================================================

class HMMStateEstimator(ProbabilisticStateEstimator):
    """
    Experimental Hidden Markov Model Estimator.
    NOTE: Currently a skeleton intended for future Baum-Welch continuous emission training.
    Not used in the default pipeline.
    """

    def __init__(self, config: Optional[EstimatorConfig] = None):
        self.config = config or EstimatorConfig()
        logger.warning("HMMStateEstimator is an experimental plugin. Using fallback logic.")

    async def observe(self, vector: HealthVector) -> StateDistribution:
        # Placeholder implementation for HMM inference
        dist = {s: 1.0/len(self.config.states) for s in self.config.states}
        return StateDistribution(
            current_state=HiddenState.HEALTHY,
            state_probabilities=dist,
            failure_probability=0.0,
            transition_confidence=0.0,
            timestamp=vector.timestamp
        )

    async def current_state(self, execution_id: str) -> Optional[HiddenState]:
        return HiddenState.HEALTHY

    async def save(self, filepath: Union[str, Path]) -> None:
        pass

    async def load(self, filepath: Union[str, Path]) -> None:
        pass


# ============================================================================
# ESTIMATOR REGISTRY
# ============================================================================

class EstimatorRegistry:
    """Dependency Injection registry for dynamically loading estimators."""
    
    def __init__(self):
        self._registry: Dict[str, type] = {
            "dtmc": DTMCStateEstimator,
            "hmm": HMMStateEstimator
        }
        self._instances: Dict[str, ProbabilisticStateEstimator] = {}

    def register(self, name: str, estimator_class: type) -> None:
        self._registry[name] = estimator_class

    def get_estimator(self, name: str = "dtmc", config: Optional[EstimatorConfig] = None) -> ProbabilisticStateEstimator:
        if name not in self._registry:
            raise EstimatorError(f"Estimator '{name}' not found in registry.")
        
        if name not in self._instances:
            self._instances[name] = self._registry[name](config=config)
            
        return self._instances[name]
