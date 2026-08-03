"""
Cognitive Health Monitor (CHM)
==============================

The Cognitive Health Monitor continuously evaluates the cognitive state of every agent
during execution. It combines telemetry, Process Reward Model (PRM) outputs, checkpoint 
metadata, and execution history into a unified Cognitive Health Vector.

This module is the central observation layer of the architecture.
It DOES NOT make orchestration decisions, predict failures, or estimate DTMC/HMM states.
It ONLY estimates the current observable cognitive condition of an agent.
"""

import asyncio
import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Union

from V3_COLAB.telemetry import TelemetryPacket
from V3_COLAB.checkpoint import ExecutionSnapshot
from V3_COLAB.prm_adapter import PRMResult

logger = logging.getLogger("CognitiveHealthMonitor")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class HealthMonitorError(Exception):
    """Base exception for all Cognitive Health Monitor operations."""
    pass


class FeatureExtractionError(HealthMonitorError):
    """Raised when feature extraction fails."""
    pass


class NormalizationError(HealthMonitorError):
    """Raised when feature normalization encounters invalid or unbounded values."""
    pass


class FusionError(HealthMonitorError):
    """Raised when fusing dimensions into a health vector fails."""
    pass


class ValidationError(HealthMonitorError):
    """Raised when a health vector fails validation constraints."""
    pass


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class HealthConfig:
    """Configuration for the Cognitive Health Monitor."""
    history_size: int = 1000
    normalization_method: str = "hybrid"  # min-max, z-score, identity, hybrid
    trend_window: int = 5
    enable_similarity: bool = True
    enable_entropy: bool = True
    enable_logprobs: bool = True
    enable_history: bool = True
    enable_dimension_confidence: bool = True


class TrendDirection(Enum):
    INCREASING = auto()
    STABLE = auto()
    DECREASING = auto()
    UNKNOWN = auto()


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass(frozen=True)
class HealthDimension:
    """Represents a single observable metric mapped to a cognitive health dimension."""
    name: str
    value: Optional[float]
    normalized_value: Optional[float]
    timestamp: float
    source: str
    confidence: float = 1.0


@dataclass(frozen=True)
class HealthVector:
    """
    Immutable representation of an agent's cognitive state at a specific checkpoint.
    All numerical fields are normalized to [0, 1] unless unavailable (None).
    """
    execution_id: str
    checkpoint_id: Optional[str]
    agent_name: str
    agent_role: str
    timestamp: float

    # Reasoning Quality
    reasoning_quality: Optional[float]
    logical_consistency: Optional[float]
    reasoning_progress: Optional[float]
    completeness: Optional[float]
    uncertainty: Optional[float]

    # Performance
    latency: Optional[float]
    token_usage: Optional[float]
    avg_step_time: Optional[float]
    reasoning_length: Optional[float]

    # Reliability
    tool_reliability: Optional[float]
    retrieval_reliability: Optional[float]
    memory_consistency: Optional[float]

    # Repetition & Utilization
    loop_score: Optional[float]
    repetition_score: Optional[float]
    context_utilization: Optional[float]

    # Advanced Metrics
    entropy: Optional[float]
    avg_log_prob: Optional[float]
    similarity_drift: Optional[float]

    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def validate(self) -> None:
        """Validate that all fields obey invariants (no NaNs, bounds 0-1)."""
        for field_name, value in self.__dict__.items():
            if isinstance(value, float):
                if math.isnan(value) or math.isinf(value):
                    raise ValidationError(f"Field '{field_name}' contains invalid float: {value}")
                if field_name == "timestamp":
                    continue
                # Some fields might occasionally slightly exceed bounds due to hybrid normalization, 
                # but we generally expect [0,1]. We clamp in normalizer, so here we just check.
                if value < 0.0 or value > 1.0:
                    logger.warning(f"Field '{field_name}' value {value} is out of normalized bounds [0, 1].")


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

class FeatureExtractor(ABC):
    """Abstract base class for extracting raw dimensions from various inputs."""

    @abstractmethod
    def extract(
        self, 
        telemetry: Optional[TelemetryPacket] = None, 
        prm: Optional[PRMResult] = None, 
        snapshot: Optional[ExecutionSnapshot] = None
    ) -> List[HealthDimension]:
        """Extract raw metrics into health dimensions."""
        pass


class DefaultFeatureExtractor(FeatureExtractor):
    """Standard feature extraction mapping inputs to raw health dimensions."""

    def extract(
        self, 
        telemetry: Optional[TelemetryPacket] = None, 
        prm: Optional[PRMResult] = None, 
        snapshot: Optional[ExecutionSnapshot] = None
    ) -> List[HealthDimension]:
        dimensions = []
        now = time.time()

        # Telemetry Features
        if telemetry:
            dimensions.append(HealthDimension("latency", telemetry.latency_ms, None, now, "telemetry"))
            dimensions.append(HealthDimension("token_usage", float(telemetry.total_tokens), None, now, "telemetry"))
            dimensions.append(HealthDimension("reasoning_length", float(telemetry.reasoning_length), None, now, "telemetry"))
            
            # Context Utilization: reason_len / context_len
            ctx_util = None
            if telemetry.context_length > 0:
                ctx_util = min(1.0, telemetry.reasoning_length / telemetry.context_length)
            dimensions.append(HealthDimension("context_utilization", ctx_util, None, now, "telemetry"))

            # Tool Reliability
            tool_rel = 1.0
            if telemetry.tool_calls > 0:
                tool_rel = 1.0 - (telemetry.tool_failures / max(1, telemetry.tool_calls))
            dimensions.append(HealthDimension("tool_reliability", tool_rel, None, now, "telemetry"))

            # Retrieval Reliability
            ret_rel = 1.0
            if telemetry.retrieval_requests > 0:
                ret_rel = 1.0 - (telemetry.retrieval_failures / max(1, telemetry.retrieval_requests))
            dimensions.append(HealthDimension("retrieval_reliability", ret_rel, None, now, "telemetry"))
            
            # Try to grab advanced metrics from metadata if pre-computed by telemetry pipeline
            features = telemetry.metadata.get("features", {})
            dimensions.append(HealthDimension("loop_score", features.get("loop_score"), None, now, "telemetry_features"))
            dimensions.append(HealthDimension("repetition_score", features.get("repeated_tokens"), None, now, "telemetry_features"))
            dimensions.append(HealthDimension("similarity_drift", features.get("reasoning_cosine_similarity"), None, now, "telemetry_features"))
            dimensions.append(HealthDimension("entropy", features.get("token_entropy"), None, now, "telemetry_features"))
            dimensions.append(HealthDimension("avg_log_prob", features.get("avg_logprob"), None, now, "telemetry_features"))

        # PRM Features
        if prm:
            dimensions.append(HealthDimension("reasoning_quality", prm.overall_reward, None, now, "prm", prm.confidence))
            dimensions.append(HealthDimension("logical_consistency", prm.reasoning_consistency, None, now, "prm", prm.confidence))
            dimensions.append(HealthDimension("completeness", prm.completeness, None, now, "prm", prm.confidence))
            dimensions.append(HealthDimension("uncertainty", prm.uncertainty, None, now, "prm", prm.confidence))

        # Checkpoint / Snapshot Features
        if snapshot:
            dimensions.append(HealthDimension("reasoning_progress", float(snapshot.step_number), None, now, "snapshot"))
            
        return dimensions


# ============================================================================
# FEATURE NORMALIZATION
# ============================================================================

class FeatureNormalizer:
    """
    Normalizes raw dimension values into the [0, 1] range.
    Supports a hybrid approach: static bounds for known domains + running min/max.
    """

    def __init__(self, config: HealthConfig):
        self.config = config
        self._lock = asyncio.Lock()
        
        # History tracks min/max for min-max scaling of unbounded features (latency, tokens)
        self._history_min: Dict[str, float] = {}
        self._history_max: Dict[str, float] = {}
        
        # Static bounds for known feature domains
        self._static_bounds: Dict[str, tuple[float, float]] = {
            "reasoning_quality": (0.0, 1.0),
            "logical_consistency": (0.0, 1.0),
            "completeness": (0.0, 1.0),
            "uncertainty": (0.0, 1.0),
            "tool_reliability": (0.0, 1.0),
            "retrieval_reliability": (0.0, 1.0),
            "context_utilization": (0.0, 1.0),
            "loop_score": (0.0, 1.0),
            "repetition_score": (0.0, 1.0),
            "similarity_drift": (0.0, 1.0),
        }

    async def _update_history(self, name: str, value: float) -> None:
        """Update rolling min/max for unbounded metrics."""
        async with self._lock:
            current_min = self._history_min.get(name, value)
            current_max = self._history_max.get(name, value)
            self._history_min[name] = min(current_min, value)
            self._history_max[name] = max(current_max, value)

    async def normalize(self, dimensions: List[HealthDimension]) -> List[HealthDimension]:
        """Normalize all dimensions."""
        normalized_dims = []
        for dim in dimensions:
            if dim.value is None:
                normalized_dims.append(HealthDimension(dim.name, dim.value, None, dim.timestamp, dim.source, dim.confidence))
                continue
                
            try:
                norm_val = await self._apply_hybrid(dim.name, float(dim.value))
                normalized_dims.append(HealthDimension(dim.name, dim.value, norm_val, dim.timestamp, dim.source, dim.confidence))
            except Exception as e:
                logger.warning(f"Normalization failed for '{dim.name}' with value {dim.value}: {e}")
                normalized_dims.append(HealthDimension(dim.name, dim.value, None, dim.timestamp, dim.source, dim.confidence))
                
        return normalized_dims

    async def _apply_hybrid(self, name: str, value: float) -> float:
        """Hybrid scaling: Use static bounds if defined, else running min-max with clamping."""
        if name in self._static_bounds:
            low, high = self._static_bounds[name]
            return max(0.0, min(1.0, (value - low) / max(1e-9, high - low)))
            
        # Unbounded metric -> use history min/max
        await self._update_history(name, value)
        
        if self.config.normalization_method == "identity":
            return max(0.0, min(1.0, value))
            
        async with self._lock:
            low = self._history_min.get(name, value)
            high = self._history_max.get(name, value)
            
        if math.isclose(low, high):
            return 0.5  # Neutral default if no variance
            
        norm_val = (value - low) / (high - low)
        
        # Invert latency and tokens so that 1.0 = good (low latency), 0.0 = bad (high latency)
        # This keeps the Health Vector intuitively 'higher is healthier' everywhere.
        if name in ("latency", "token_usage", "avg_step_time", "entropy"):
            norm_val = 1.0 - norm_val
            
        return max(0.0, min(1.0, norm_val))


# ============================================================================
# FEATURE FUSION
# ============================================================================

class FeatureFusionEngine:
    """Aggregates standardized normalized dimensions into a single HealthVector."""

    def fuse(
        self, 
        dimensions: List[HealthDimension], 
        execution_id: str,
        checkpoint_id: Optional[str],
        agent_name: str,
        agent_role: str,
        timestamp: float
    ) -> HealthVector:
        """Combine dimensions by mapping them directly to vector fields."""
        dim_map = {d.name: d.normalized_value for d in dimensions}
        
        vector = HealthVector(
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            agent_name=agent_name,
            agent_role=agent_role,
            timestamp=timestamp,
            reasoning_quality=dim_map.get("reasoning_quality"),
            logical_consistency=dim_map.get("logical_consistency"),
            reasoning_progress=dim_map.get("reasoning_progress"),
            completeness=dim_map.get("completeness"),
            uncertainty=dim_map.get("uncertainty"),
            latency=dim_map.get("latency"),
            token_usage=dim_map.get("token_usage"),
            avg_step_time=dim_map.get("avg_step_time"),
            reasoning_length=dim_map.get("reasoning_length"),
            tool_reliability=dim_map.get("tool_reliability"),
            retrieval_reliability=dim_map.get("retrieval_reliability"),
            memory_consistency=dim_map.get("memory_consistency"),
            loop_score=dim_map.get("loop_score"),
            repetition_score=dim_map.get("repetition_score"),
            context_utilization=dim_map.get("context_utilization"),
            entropy=dim_map.get("entropy"),
            avg_log_prob=dim_map.get("avg_log_prob"),
            similarity_drift=dim_map.get("similarity_drift")
        )
        vector.validate()
        return vector


# ============================================================================
# HEALTH HISTORY & TRENDS
# ============================================================================

class HealthHistory:
    """Thread-safe rolling history for trend analysis of HealthVectors."""

    def __init__(self, config: HealthConfig):
        self.config = config
        self._history: Dict[str, List[HealthVector]] = {}
        self._lock = asyncio.Lock()

    async def add(self, vector: HealthVector) -> None:
        """Append a new vector to the history."""
        key = f"{vector.execution_id}:{vector.agent_name}"
        async with self._lock:
            if key not in self._history:
                self._history[key] = []
            self._history[key].append(vector)
            if len(self._history[key]) > self.config.history_size:
                self._history[key].pop(0)

    async def last(self, execution_id: str, agent_name: str) -> Optional[HealthVector]:
        """Get the most recent vector."""
        key = f"{execution_id}:{agent_name}"
        async with self._lock:
            return self._history[key][-1] if self._history.get(key) else None

    async def history(self, execution_id: str, agent_name: str) -> List[HealthVector]:
        """Get the full rolling history."""
        key = f"{execution_id}:{agent_name}"
        async with self._lock:
            return list(self._history.get(key, []))

    async def window(self, execution_id: str, agent_name: str, size: int) -> List[HealthVector]:
        """Get the most recent 'size' vectors."""
        key = f"{execution_id}:{agent_name}"
        async with self._lock:
            return list(self._history.get(key, [])[-size:])

    async def trend(self, execution_id: str, agent_name: str, field_name: str) -> TrendDirection:
        """Estimate the recent trend of a specific health field."""
        vectors = await self.window(execution_id, agent_name, self.config.trend_window)
        if len(vectors) < 2:
            return TrendDirection.UNKNOWN

        values = [getattr(v, field_name) for v in vectors if getattr(v, field_name) is not None]
        if len(values) < 2:
            return TrendDirection.UNKNOWN

        diff = values[-1] - values[0]
        if abs(diff) < 0.05:  # Tolerance for 'stable'
            return TrendDirection.STABLE
        return TrendDirection.INCREASING if diff > 0 else TrendDirection.DECREASING


# ============================================================================
# OBSERVER PATTERN
# ============================================================================

HealthObserverCallback = Callable[[HealthVector], Union[None, Awaitable[None]]]


class HealthObserver:
    """Event bus for health vector publications."""

    def __init__(self):
        self._subscribers: List[HealthObserverCallback] = []
        self._lock = asyncio.Lock()

    async def subscribe(self, callback: HealthObserverCallback) -> None:
        async with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    async def unsubscribe(self, callback: HealthObserverCallback) -> None:
        async with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    async def publish(self, vector: HealthVector) -> None:
        """Dispatch vector to all subscribers."""
        async with self._lock:
            subs = list(self._subscribers)
        
        for sub in subs:
            try:
                res = sub(vector)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"HealthObserver subscriber failed: {e}")


# ============================================================================
# MAIN API
# ============================================================================

class CognitiveHealthMonitor:
    """
    Central API for the Cognitive Health subsystem.
    Coordinates extraction, normalization, fusion, storage, and publishing.
    """

    def __init__(
        self, 
        config: Optional[HealthConfig] = None,
        extractor: Optional[FeatureExtractor] = None,
    ):
        self.config = config or HealthConfig()
        self.extractor = extractor or DefaultFeatureExtractor()
        self.normalizer = FeatureNormalizer(self.config)
        self.fusion = FeatureFusionEngine()
        self.history_mgr = HealthHistory(self.config)
        self.observer = HealthObserver()

    async def observe(
        self,
        execution_id: str,
        agent_name: str,
        agent_role: str,
        telemetry: Optional[TelemetryPacket] = None,
        prm: Optional[PRMResult] = None,
        snapshot: Optional[ExecutionSnapshot] = None
    ) -> HealthVector:
        """
        Process incoming observations into a unified HealthVector.
        """
        checkpoint_id = snapshot.checkpoint_id if snapshot else None
        if not checkpoint_id and telemetry:
            checkpoint_id = telemetry.checkpoint_id

        # 1. Feature Extraction
        try:
            raw_dims = self.extractor.extract(telemetry, prm, snapshot)
        except Exception as e:
            raise FeatureExtractionError(f"Failed to extract health features: {e}")

        # 2. Normalization
        try:
            norm_dims = await self.normalizer.normalize(raw_dims)
        except Exception as e:
            raise NormalizationError(f"Failed to normalize health features: {e}")

        # 3. Fusion
        try:
            vector = self.fusion.fuse(
                dimensions=norm_dims,
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                agent_name=agent_name,
                agent_role=agent_role,
                timestamp=time.time()
            )
        except Exception as e:
            raise FusionError(f"Failed to fuse health dimensions: {e}")

        # 4. History Tracking
        if self.config.enable_history:
            await self.history_mgr.add(vector)

        # 5. Publish
        await self.observer.publish(vector)
        logger.info(f"Published HealthVector for agent '{agent_name}' (exec: {execution_id}).")
        return vector

    async def subscribe(self, callback: HealthObserverCallback) -> None:
        """Subscribe to published HealthVectors."""
        await self.observer.subscribe(callback)

    async def latest(self, execution_id: str, agent_name: str) -> Optional[HealthVector]:
        """Retrieve the most recent HealthVector."""
        return await self.history_mgr.last(execution_id, agent_name)

    async def history(self, execution_id: str, agent_name: str) -> List[HealthVector]:
        """Retrieve the full vector history."""
        return await self.history_mgr.history(execution_id, agent_name)

    async def window(self, execution_id: str, agent_name: str, size: int) -> List[HealthVector]:
        """Retrieve the sliding window history."""
        return await self.history_mgr.window(execution_id, agent_name, size)

    async def trend(self, execution_id: str, agent_name: str, field_name: str) -> TrendDirection:
        """Calculate the trend direction of a specific field."""
        return await self.history_mgr.trend(execution_id, agent_name, field_name)
