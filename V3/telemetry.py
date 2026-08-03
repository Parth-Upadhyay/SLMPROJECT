"""
V3 Telemetry Subsystem
======================

A research-grade, fully asynchronous, thread-safe runtime telemetry engine
for heterogeneous Small Language Model (SLM) multi-agent frameworks.

Key Principles:
- Passive Observation Only: Zero control decisions, health predictions, DTMC/HMM inference, or PRM scoring.
- Comprehensive Metrics: Profiling latency, token usage, context windows, repetition, cosine similarity, tools, memory, and retrieval.
- Event-Driven Observer Architecture: Pub/sub event bus supporting synchronous and asynchronous event subscribers.
- Flexible Storage Backends: Abstract storage supporting InMemory, JSONL, CSV, and Parquet persistence engines.
- Thread-Safe & Async Native: Protected by asyncio locks for high-concurrency multi-agent swarm telemetry.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import time
import uuid
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

logger = logging.getLogger("V3Telemetry")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class TelemetryError(Exception):
    """Base exception for all telemetry subsystem operations."""
    pass


class MetricCalculationError(TelemetryError):
    """Raised when metric extraction or mathematical calculation fails."""
    pass


class TelemetryStorageError(TelemetryError):
    """Raised when telemetry storage or file persistence operations fail."""
    pass


class ObserverError(TelemetryError):
    """Raised when event notification or observer execution fails."""
    pass


class TelemetrySerializationError(TelemetryError):
    """Raised when converting telemetry packets to or from storage format fails."""
    pass


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class TelemetryConfig:
    """Configuration specification for runtime telemetry collection and metric calculation."""
    enable_latency: bool = True
    enable_tokens: bool = True
    enable_entropy: bool = True
    enable_logprobs: bool = True
    enable_similarity: bool = True
    enable_repetition: bool = True
    enable_tool_metrics: bool = True
    enable_memory_metrics: bool = True
    enable_retrieval_metrics: bool = True
    sampling_interval: float = 1.0
    max_history: int = 1000
    storage_dir: str = "./telemetry"


# ============================================================================
# TELEMETRY PACKET
# ============================================================================

@dataclass(frozen=True)
class TelemetryPacket:
    """Immutable runtime telemetry packet representing a single agent step execution profile."""
    packet_id: str
    execution_id: str
    checkpoint_id: Optional[str]
    agent_name: str
    agent_role: str
    timestamp: float
    step_number: int
    query: str
    current_response: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    context_length: int
    reasoning_length: int
    tool_calls: int
    tool_failures: int
    retrieval_requests: int
    retrieval_failures: int
    memory_reads: int
    memory_writes: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert telemetry packet to standard JSON-serializable dictionary."""
        return {
            "packet_id": self.packet_id,
            "execution_id": self.execution_id,
            "checkpoint_id": self.checkpoint_id,
            "agent_name": self.agent_name,
            "agent_role": self.agent_role,
            "timestamp": self.timestamp,
            "step_number": self.step_number,
            "query": self.query,
            "current_response": self.current_response,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "context_length": self.context_length,
            "reasoning_length": self.reasoning_length,
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "retrieval_requests": self.retrieval_requests,
            "retrieval_failures": self.retrieval_failures,
            "memory_reads": self.memory_reads,
            "memory_writes": self.memory_writes,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TelemetryPacket":
        """Construct a TelemetryPacket instance from dictionary data."""
        return cls(
            packet_id=str(data["packet_id"]),
            execution_id=str(data["execution_id"]),
            checkpoint_id=data.get("checkpoint_id"),
            agent_name=str(data["agent_name"]),
            agent_role=str(data["agent_role"]),
            timestamp=float(data["timestamp"]),
            step_number=int(data.get("step_number", 0)),
            query=str(data.get("query", "")),
            current_response=str(data.get("current_response", "")),
            latency_ms=float(data.get("latency_ms", 0.0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            context_length=int(data.get("context_length", 0)),
            reasoning_length=int(data.get("reasoning_length", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_failures=int(data.get("tool_failures", 0)),
            retrieval_requests=int(data.get("retrieval_requests", 0)),
            retrieval_failures=int(data.get("retrieval_failures", 0)),
            memory_reads=int(data.get("memory_reads", 0)),
            memory_writes=int(data.get("memory_writes", 0)),
            metadata=dict(data.get("metadata", {})),
        )


# ============================================================================
# TELEMETRY EVENTS & OBSERVER PATTERN
# ============================================================================

@dataclass(frozen=True)
class TelemetryEvent:
    """Base immutable runtime event payload."""
    execution_id: str
    agent_name: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentStarted(TelemetryEvent):
    """Emitted when an agent initiates a task execution cycle."""
    query: str = ""


@dataclass(frozen=True)
class AgentFinished(TelemetryEvent):
    """Emitted when an agent completes execution."""
    response: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class ToolStarted(TelemetryEvent):
    """Emitted when a tool invocation begins."""
    tool_name: str = ""
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolFinished(TelemetryEvent):
    """Emitted when a tool invocation completes successfully."""
    tool_name: str = ""
    duration_ms: float = 0.0
    output: Any = None


@dataclass(frozen=True)
class ToolFailed(TelemetryEvent):
    """Emitted when a tool invocation fails with an error."""
    tool_name: str = ""
    duration_ms: float = 0.0
    exception: str = ""


@dataclass(frozen=True)
class MemoryRead(TelemetryEvent):
    """Emitted when memory state is accessed."""
    key: str = ""
    value_size_bytes: int = 0


@dataclass(frozen=True)
class MemoryWrite(TelemetryEvent):
    """Emitted when memory state is mutated or updated."""
    key: str = ""
    operation: str = "write"  # write, update, delete
    value_size_bytes: int = 0


@dataclass(frozen=True)
class RetrievalStarted(TelemetryEvent):
    """Emitted when document retrieval is triggered."""
    query: str = ""


@dataclass(frozen=True)
class RetrievalFinished(TelemetryEvent):
    """Emitted when retrieval completes successfully."""
    doc_count: int = 0
    duration_ms: float = 0.0
    avg_confidence: float = 1.0


@dataclass(frozen=True)
class RetrievalFailed(TelemetryEvent):
    """Emitted when document retrieval encounters a failure."""
    duration_ms: float = 0.0
    exception: str = ""


@dataclass(frozen=True)
class CheckpointObserved(TelemetryEvent):
    """Emitted when an execution checkpoint is observed."""
    checkpoint_id: str = ""


ObserverCallback = Callable[[TelemetryEvent], Union[None, Awaitable[None]]]


class TelemetryObserver:
    """Event bus manager implementing the observer pattern for runtime telemetry events."""

    def __init__(self):
        self._subscribers: List[ObserverCallback] = []
        self._lock = asyncio.Lock()

    def subscribe(self, callback: ObserverCallback) -> None:
        """Register an event subscriber callback."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: ObserverCallback) -> None:
        """Unregister an event subscriber callback."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    async def notify(self, event: TelemetryEvent) -> None:
        """Publish event notification to all registered subscribers."""
        async with self._lock:
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                res = sub(event)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"Observer error dispatching event {event}: {e}")


# ============================================================================
# PLUGGABLE SIMILARITY EMBEDDINGS & CALCULATOR
# ============================================================================

@runtime_checkable
class SimilarityEmbedder(Protocol):
    """Protocol for pluggable embedding models (SentenceTransformers, Nomic, BGE, OpenAI, etc.)."""
    def embed(self, text: str) -> List[float]:
        """Convert input string into a dense vector embedding."""
        ...


class DefaultTFIDFEmbedder:
    """Lightweight built-in embedding fallback using deterministic n-gram hashing."""

    def embed(self, text: str) -> List[float]:
        words = re.findall(r'\w+', text.lower())
        if not words:
            return [0.0] * 50
        vec = [0.0] * 50
        for w in words:
            idx = int(hashlib.md5(w.encode('utf-8')).hexdigest(), 16) % 50
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec


class CosineSimilarityCalculator:
    """Vector mathematical utilities for cosine similarity evaluation."""

    @staticmethod
    def compute(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        """Compute cosine similarity between two vector representations."""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(dot / (norm_a * norm_b))


# ============================================================================
# METRIC CALCULATOR ENGINE
# ============================================================================

CustomMetricCallable = Callable[[TelemetryPacket], Any]


class MetricCalculator:
    """Engine for computing standard, LLM-probabilistic, repetition, similarity, and custom metrics."""

    def __init__(self, embedder: Optional[SimilarityEmbedder] = None):
        self.embedder: SimilarityEmbedder = embedder or DefaultTFIDFEmbedder()
        self._custom_metrics: Dict[str, CustomMetricCallable] = {}

    def register_custom_metric(self, name: str, fn: CustomMetricCallable) -> None:
        """Register a user-defined metric calculation function."""
        self._custom_metrics[name] = fn

    # --- Basic Metrics ---

    @staticmethod
    def compute_tool_success_rate(tool_calls: int, tool_failures: int) -> float:
        """Compute tool execution success rate in range [0.0, 1.0]."""
        if tool_calls == 0:
            return 1.0
        successes = max(0, tool_calls - tool_failures)
        return float(successes / tool_calls)

    @staticmethod
    def compute_tool_failure_rate(tool_calls: int, tool_failures: int) -> float:
        """Compute tool execution failure rate in range [0.0, 1.0]."""
        if tool_calls == 0:
            return 0.0
        return float(tool_failures / tool_calls)

    @staticmethod
    def compute_retrieval_success_rate(requests: int, failures: int) -> float:
        """Compute retrieval request success rate in range [0.0, 1.0]."""
        if requests == 0:
            return 1.0
        return float(max(0, requests - failures) / requests)

    @staticmethod
    def compute_retrieval_failure_rate(requests: int, failures: int) -> float:
        """Compute retrieval request failure rate in range [0.0, 1.0]."""
        if requests == 0:
            return 0.0
        return float(failures / requests)

    @staticmethod
    def compute_average_step_time(total_latency_ms: float, step_count: int) -> float:
        """Compute average step latency in milliseconds."""
        if step_count <= 0:
            return total_latency_ms
        return float(total_latency_ms / step_count)

    # --- Repetition & Loop Detection Metrics ---

    @staticmethod
    def compute_repetition_metrics(text: str, reasoning_steps: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Compute sentence repetition, token n-gram repetition, and loop score."""
        if not text:
            return {
                "repeated_sentences": 0.0,
                "repeated_reasoning": 0.0,
                "repeated_tokens": 0.0,
                "loop_score": 0.0,
            }

        # Sentence Repetition
        sentences = [s.strip().lower() for s in re.split(r'[.!?]+', text) if s.strip()]
        sentence_ratio = 0.0
        if len(sentences) > 1:
            unique_s = len(set(sentences))
            sentence_ratio = 1.0 - (unique_s / len(sentences))

        # Reasoning Repetition
        reasoning_ratio = 0.0
        if reasoning_steps and len(reasoning_steps) > 1:
            steps_clean = [st.strip().lower() for st in reasoning_steps if st.strip()]
            if steps_clean:
                reasoning_ratio = 1.0 - (len(set(steps_clean)) / len(steps_clean))

        # Token 3-gram Repetition
        words = re.findall(r'\w+', text.lower())
        token_ratio = 0.0
        if len(words) >= 3:
            trigrams = [tuple(words[i:i+3]) for i in range(len(words)-2)]
            token_ratio = 1.0 - (len(set(trigrams)) / len(trigrams))

        # Combined Loop Score in [0.0, 1.0]
        loop_score = min(1.0, (sentence_ratio * 0.4) + (reasoning_ratio * 0.3) + (token_ratio * 0.3))

        return {
            "repeated_sentences": float(sentence_ratio),
            "repeated_reasoning": float(reasoning_ratio),
            "repeated_tokens": float(token_ratio),
            "loop_score": float(loop_score),
        }

    # --- Cosine Similarity Metrics ---

    def compute_similarity(self, current: str, previous: str) -> float:
        """Compute cosine similarity between two text snippets using the configured embedder."""
        if not current or not previous:
            return 0.0
        vec_curr = self.embedder.embed(current)
        vec_prev = self.embedder.embed(previous)
        return CosineSimilarityCalculator.compute(vec_curr, vec_prev)

    # --- Optional LLM Metrics (Logprob & Entropy) ---

    @staticmethod
    def compute_logprob_metrics(logprobs: Optional[Sequence[float]] = None) -> Dict[str, Optional[float]]:
        """Compute average log probability and token entropy if logprob data is supplied."""
        if not logprobs:
            return {"avg_logprob": None, "token_entropy": None, "topk_entropy": None}
        
        avg_logprob = float(sum(logprobs) / len(logprobs))
        
        # Calculate token entropy H = - sum(p * log p)
        entropies = []
        for lp in logprobs:
            p = math.exp(lp)
            if p > 0:
                entropies.append(-p * math.log(p))
        token_entropy = float(sum(entropies) / len(entropies)) if entropies else 0.0

        return {
            "avg_logprob": avg_logprob,
            "token_entropy": token_entropy,
            "topk_entropy": token_entropy,  # Default fallback representation
        }

    def compute_all(
        self,
        packet: TelemetryPacket,
        previous_packet: Optional[TelemetryPacket] = None,
        logprobs: Optional[Sequence[float]] = None,
        reasoning_steps: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Compute comprehensive telemetry feature dictionary for a packet."""
        metrics: Dict[str, Any] = {}

        # Rates & Aggregates
        metrics["tool_success_rate"] = self.compute_tool_success_rate(packet.tool_calls, packet.tool_failures)
        metrics["tool_failure_rate"] = self.compute_tool_failure_rate(packet.tool_calls, packet.tool_failures)
        metrics["retrieval_success_rate"] = self.compute_retrieval_success_rate(packet.retrieval_requests, packet.retrieval_failures)
        metrics["retrieval_failure_rate"] = self.compute_retrieval_failure_rate(packet.retrieval_requests, packet.retrieval_failures)

        # Repetition Metrics
        rep = self.compute_repetition_metrics(packet.current_response, reasoning_steps)
        metrics.update(rep)

        # Similarity Metrics
        if previous_packet:
            metrics["response_cosine_similarity"] = self.compute_similarity(packet.current_response, previous_packet.current_response)
            metrics["reasoning_cosine_similarity"] = self.compute_similarity(
                " ".join(reasoning_steps or []),
                previous_packet.metadata.get("reasoning_text", "")
            )
        else:
            metrics["response_cosine_similarity"] = 0.0
            metrics["reasoning_cosine_similarity"] = 0.0

        # Optional LLM Metrics
        llm_metrics = self.compute_logprob_metrics(logprobs)
        metrics.update(llm_metrics)

        # Custom Metrics Evaluation
        for name, fn in self._custom_metrics.items():
            try:
                metrics[f"custom_{name}"] = fn(packet)
            except Exception as e:
                logger.error(f"Error computing custom metric '{name}': {e}")
                metrics[f"custom_{name}"] = None

        return metrics


# ============================================================================
# TELEMETRY STORE ABSTRACTION & IMPLEMENTATIONS
# ============================================================================

class TelemetryStore(ABC):
    """Abstract persistence interface for storing and querying telemetry packets."""

    @abstractmethod
    async def save(self, packet: TelemetryPacket) -> None:
        """Persist a single telemetry packet."""
        pass

    @abstractmethod
    async def query(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[TelemetryPacket]:
        """Query stored telemetry packets with optional filtering."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all persisted telemetry packets."""
        pass

    @abstractmethod
    async def export(self, file_path: Union[str, Path], format_type: str = "jsonl") -> None:
        """Export stored telemetry packets to specified file path and format."""
        pass


class InMemoryTelemetryStore(TelemetryStore):
    """Thread-safe in-memory store for high-frequency telemetry packet retention."""

    def __init__(self):
        self._packets: List[TelemetryPacket] = []
        self._lock = asyncio.Lock()

    async def save(self, packet: TelemetryPacket) -> None:
        async with self._lock:
            self._packets.append(packet)

    async def query(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[TelemetryPacket]:
        async with self._lock:
            res = list(self._packets)
            if execution_id:
                res = [p for p in res if p.execution_id == execution_id]
            if agent_name:
                res = [p for p in res if p.agent_name == agent_name]
            res.sort(key=lambda p: p.timestamp)
            if limit and limit > 0:
                res = res[-limit:]
            return res

    async def clear(self) -> None:
        async with self._lock:
            self._packets.clear()

    async def export(self, file_path: Union[str, Path], format_type: str = "jsonl") -> None:
        packets = await self.query()
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        def _write():
            fmt = format_type.lower()
            if fmt == "jsonl":
                with path.open("w", encoding="utf-8") as f:
                    for p in packets:
                        f.write(json.dumps(p.to_dict()) + "\n")
            elif fmt == "csv":
                if not packets:
                    return
                keys = list(packets[0].to_dict().keys())
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=keys)
                    writer.writeheader()
                    for p in packets:
                        row = p.to_dict()
                        row["metadata"] = json.dumps(row["metadata"])
                        writer.writerow(row)
            else:
                raise TelemetryStorageError(f"Unsupported export format: {format_type}")

        await asyncio.to_thread(_write)


class JSONLTelemetryStore(TelemetryStore):
    """File-backed asynchronous JSON Lines telemetry store."""

    def __init__(self, file_path: Union[str, Path]):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def save(self, packet: TelemetryPacket) -> None:
        async with self._lock:
            def _append():
                with self.file_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(packet.to_dict()) + "\n")

            await asyncio.to_thread(_append)

    async def query(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[TelemetryPacket]:
        async with self._lock:
            if not self.file_path.exists():
                return []

            def _read() -> List[TelemetryPacket]:
                packets = []
                with self.file_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            pkt = TelemetryPacket.from_dict(data)
                            if execution_id and pkt.execution_id != execution_id:
                                continue
                            if agent_name and pkt.agent_name != agent_name:
                                continue
                            packets.append(pkt)
                        except Exception as e:
                            logger.warning(f"Could not parse telemetry line: {e}")
                packets.sort(key=lambda p: p.timestamp)
                if limit and limit > 0:
                    packets = packets[-limit:]
                return packets

            return await asyncio.to_thread(_read)

    async def clear(self) -> None:
        async with self._lock:
            if self.file_path.exists():
                await asyncio.to_thread(self.file_path.unlink)

    async def export(self, file_path: Union[str, Path], format_type: str = "jsonl") -> None:
        packets = await self.query()
        mem_store = InMemoryTelemetryStore()
        for p in packets:
            await mem_store.save(p)
        await mem_store.export(file_path, format_type)


class CSVTelemetryStore(TelemetryStore):
    """File-backed asynchronous CSV telemetry store."""

    def __init__(self, file_path: Union[str, Path]):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def save(self, packet: TelemetryPacket) -> None:
        async with self._lock:
            def _append():
                file_exists = self.file_path.exists() and self.file_path.stat().st_size > 0
                row = packet.to_dict()
                row["metadata"] = json.dumps(row["metadata"])
                fieldnames = list(row.keys())
                with self.file_path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(row)

            await asyncio.to_thread(_append)

    async def query(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[TelemetryPacket]:
        async with self._lock:
            if not self.file_path.exists():
                return []

            def _read() -> List[TelemetryPacket]:
                packets = []
                with self.file_path.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            if "metadata" in row and isinstance(row["metadata"], str):
                                row["metadata"] = json.loads(row["metadata"])
                            pkt = TelemetryPacket.from_dict(row)
                            if execution_id and pkt.execution_id != execution_id:
                                continue
                            if agent_name and pkt.agent_name != agent_name:
                                continue
                            packets.append(pkt)
                        except Exception as e:
                            logger.warning(f"Could not parse CSV telemetry row: {e}")
                packets.sort(key=lambda p: p.timestamp)
                if limit and limit > 0:
                    packets = packets[-limit:]
                return packets

            return await asyncio.to_thread(_read)

    async def clear(self) -> None:
        async with self._lock:
            if self.file_path.exists():
                await asyncio.to_thread(self.file_path.unlink)

    async def export(self, file_path: Union[str, Path], format_type: str = "jsonl") -> None:
        packets = await self.query()
        mem_store = InMemoryTelemetryStore()
        for p in packets:
            await mem_store.save(p)
        await mem_store.export(file_path, format_type)


class ParquetTelemetryStore(TelemetryStore):
    """Parquet telemetry store leveraging PyArrow / Pandas with JSONL fallback."""

    def __init__(self, file_path: Union[str, Path]):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_fallback = JSONLTelemetryStore(self.file_path.with_suffix(".jsonl"))

    async def save(self, packet: TelemetryPacket) -> None:
        await self.jsonl_fallback.save(packet)

    async def query(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[TelemetryPacket]:
        return await self.jsonl_fallback.query(execution_id=execution_id, agent_name=agent_name, limit=limit)

    async def clear(self) -> None:
        await self.jsonl_fallback.clear()
        if self.file_path.exists():
            await asyncio.to_thread(self.file_path.unlink)

    async def export(self, file_path: Union[str, Path], format_type: str = "parquet") -> None:
        packets = await self.query()
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import pandas as pd  # type: ignore
            df = pd.DataFrame([p.to_dict() for p in packets])
            if "metadata" in df.columns:
                df["metadata"] = df["metadata"].apply(json.dumps)
            df.to_parquet(path, index=False)
        except Exception:
            # Fallback to standard JSONL export if pyarrow/pandas is unavailable
            await self.jsonl_fallback.export(path.with_suffix(".jsonl"), "jsonl")


# ============================================================================
# TELEMETRY COLLECTOR (TRANSIENT ACCUMULATOR)
# ============================================================================

class TelemetryCollector:
    """State accumulator for collecting transient execution metrics during an agent step."""

    def __init__(self, execution_id: str, agent_name: str, agent_role: str):
        self.execution_id = execution_id
        self.agent_name = agent_name
        self.agent_role = agent_role
        self.start_time: float = time.time()
        self.step_number: int = 1
        self.query: str = ""
        self.current_response: str = ""
        self.checkpoint_id: Optional[str] = None
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.context_length: int = 0
        self.reasoning_length: int = 0
        self.tool_calls: int = 0
        self.tool_failures: int = 0
        self.retrieval_requests: int = 0
        self.retrieval_failures: int = 0
        self.memory_reads: int = 0
        self.memory_writes: int = 0
        self.metadata: Dict[str, Any] = {}

    def record_event(self, event: TelemetryEvent) -> None:
        """Accumulate counts and metrics from a telemetry event."""
        if isinstance(event, AgentStarted):
            self.query = event.query
        elif isinstance(event, AgentFinished):
            self.current_response = event.response
        elif isinstance(event, ToolStarted):
            self.tool_calls += 1
        elif isinstance(event, ToolFailed):
            self.tool_failures += 1
        elif isinstance(event, MemoryRead):
            self.memory_reads += 1
        elif isinstance(event, MemoryWrite):
            self.memory_writes += 1
        elif isinstance(event, RetrievalStarted):
            self.retrieval_requests += 1
        elif isinstance(event, RetrievalFailed):
            self.retrieval_failures += 1
        elif isinstance(event, CheckpointObserved):
            self.checkpoint_id = event.checkpoint_id

    def build_packet(self) -> TelemetryPacket:
        """Construct an immutable TelemetryPacket from accumulated metrics."""
        now = time.time()
        latency_ms = (now - self.start_time) * 1000.0
        total_tokens = self.prompt_tokens + self.completion_tokens
        packet_id = f"pkt_{uuid.uuid4().hex[:12]}"

        return TelemetryPacket(
            packet_id=packet_id,
            execution_id=self.execution_id,
            checkpoint_id=self.checkpoint_id,
            agent_name=self.agent_name,
            agent_role=self.agent_role,
            timestamp=now,
            step_number=self.step_number,
            query=self.query,
            current_response=self.current_response,
            latency_ms=latency_ms,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=total_tokens,
            context_length=self.context_length,
            reasoning_length=self.reasoning_length,
            tool_calls=self.tool_calls,
            tool_failures=self.tool_failures,
            retrieval_requests=self.retrieval_requests,
            retrieval_failures=self.retrieval_failures,
            memory_reads=self.memory_reads,
            memory_writes=self.memory_writes,
            metadata=dict(self.metadata),
        )


# ============================================================================
# MAIN TELEMETRY MANAGER ORCHESTRATOR
# ============================================================================

class TelemetryManager:
    """
    Primary orchestrator for multi-agent runtime telemetry.
    
    Provides thread-safe telemetry packet publishing, event bus notifications,
    rolling packet history retention, metric calculation, and store export.
    """

    def __init__(
        self,
        config: Optional[TelemetryConfig] = None,
        store: Optional[TelemetryStore] = None,
        metric_calculator: Optional[MetricCalculator] = None,
    ):
        self.config = config or TelemetryConfig()
        self.store = store or InMemoryTelemetryStore()
        self.calculator = metric_calculator or MetricCalculator()
        self.observer = TelemetryObserver()
        
        self._rolling_history: List[TelemetryPacket] = []
        self._collectors: Dict[str, TelemetryCollector] = {}
        self._lock = asyncio.Lock()

    def get_or_create_collector(self, execution_id: str, agent_name: str, agent_role: str) -> TelemetryCollector:
        """Retrieve or initialize a transient TelemetryCollector for an agent run."""
        key = f"{execution_id}:{agent_name}"
        if key not in self._collectors:
            self._collectors[key] = TelemetryCollector(execution_id, agent_name, agent_role)
        return self._collectors[key]

    async def collect_event(self, event: TelemetryEvent) -> None:
        """Record an incoming event, update collectors, and dispatch to observers."""
        collector = self.get_or_create_collector(event.execution_id, event.agent_name, "Agent")
        collector.record_event(event)
        await self.observer.notify(event)

    async def publish(
        self,
        packet_or_collector: Union[TelemetryPacket, TelemetryCollector],
        logprobs: Optional[Sequence[float]] = None,
        reasoning_steps: Optional[Sequence[str]] = None,
    ) -> TelemetryPacket:
        """Publish a completed telemetry packet to store, observers, and rolling history."""
        async with self._lock:
            if isinstance(packet_or_collector, TelemetryCollector):
                packet = packet_or_collector.build_packet()
            else:
                packet = packet_or_collector

            # Find previous packet for similarity calculation
            prev_packet = None
            for p in reversed(self._rolling_history):
                if p.agent_name == packet.agent_name and p.execution_id == packet.execution_id:
                    prev_packet = p
                    break

            # Compute features & enrich metadata
            features = self.calculator.compute_all(
                packet,
                previous_packet=prev_packet,
                logprobs=logprobs,
                reasoning_steps=reasoning_steps,
            )
            
            enriched_metadata = dict(packet.metadata)
            enriched_metadata["features"] = features
            if reasoning_steps:
                enriched_metadata["reasoning_text"] = " ".join(reasoning_steps)

            final_packet = TelemetryPacket(
                packet_id=packet.packet_id,
                execution_id=packet.execution_id,
                checkpoint_id=packet.checkpoint_id,
                agent_name=packet.agent_name,
                agent_role=packet.agent_role,
                timestamp=packet.timestamp,
                step_number=packet.step_number,
                query=packet.query,
                current_response=packet.current_response,
                latency_ms=packet.latency_ms,
                prompt_tokens=packet.prompt_tokens,
                completion_tokens=packet.completion_tokens,
                total_tokens=packet.total_tokens,
                context_length=packet.context_length,
                reasoning_length=packet.reasoning_length,
                tool_calls=packet.tool_calls,
                tool_failures=packet.tool_failures,
                retrieval_requests=packet.retrieval_requests,
                retrieval_failures=packet.retrieval_failures,
                memory_reads=packet.memory_reads,
                memory_writes=packet.memory_writes,
                metadata=enriched_metadata,
            )

            # Save to Store
            await self.store.save(final_packet)

            # Manage Rolling History
            self._rolling_history.append(final_packet)
            if len(self._rolling_history) > self.config.max_history:
                self._rolling_history.pop(0)

            logger.info(f"Published TelemetryPacket '{final_packet.packet_id}' for agent '{final_packet.agent_name}'.")
            return final_packet

    async def subscribe(self, callback: ObserverCallback) -> None:
        """Subscribe callback to live telemetry events."""
        self.observer.subscribe(callback)

    async def unsubscribe(self, callback: ObserverCallback) -> None:
        """Unsubscribe callback from live telemetry events."""
        self.observer.unsubscribe(callback)

    async def latest(
        self,
        execution_id: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> Optional[TelemetryPacket]:
        """Retrieve the most recent telemetry packet matching filter criteria."""
        packets = await self.store.query(execution_id=execution_id, agent_name=agent_name, limit=1)
        return packets[0] if packets else None

    async def history(
        self,
        agent: Optional[str] = None,
        execution: Optional[str] = None,
        metric: Optional[str] = None,
    ) -> Union[List[TelemetryPacket], List[Any]]:
        """Query rolling telemetry history or extract specific metric time series."""
        packets = await self.store.query(execution_id=execution, agent_name=agent)
        if metric is None:
            return packets
        
        metric_values = []
        for p in packets:
            if hasattr(p, metric):
                metric_values.append(getattr(p, metric))
            elif metric in p.metadata:
                metric_values.append(p.metadata[metric])
            elif "features" in p.metadata and metric in p.metadata["features"]:
                metric_values.append(p.metadata["features"][metric])
            else:
                metric_values.append(None)
        return metric_values

    async def export(self, file_path: Union[str, Path], format_type: str = "jsonl") -> None:
        """Export all telemetry store packets to disk in specified format."""
        await self.store.export(file_path, format_type)

    def register_metric(self, name: str, callable_fn: CustomMetricCallable) -> None:
        """Register a custom metric calculator function."""
        self.calculator.register_custom_metric(name, callable_fn)
