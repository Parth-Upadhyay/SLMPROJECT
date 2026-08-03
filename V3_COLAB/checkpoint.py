"""
V3 Checkpoint Management System
===============================

A research-grade, fully asynchronous, thread-safe execution checkpoint management system
for a heterogeneous multi-agent Small Language Model (SLM) framework.

Key Principles & Capabilities:
- Immutability: Execution snapshots are frozen dataclasses validated with SHA-256 checksums.
- Clean Separation: Manages strictly execution snapshots (no telemetry, PRM, or controller logic).
- Asynchronous & Thread-Safe: Core methods use asyncio locks and async file/memory storage.
- Pluggable Storage & Serialization: Supports InMemoryStore, FileStore, JSON, and MessagePack.
- Flexible Retention: Pluggable policies (KeepLastN, KeepEveryNth, KeepCriticalOnly).
- Event Emission: Observer pattern for lifecycle events (Created, Deleted, Restored, Compressed, Loaded).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import gzip
import hashlib
import json
import logging
from pathlib import Path
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

try:
    import msgpack  # type: ignore
except ImportError:
    msgpack = None

logger = logging.getLogger("V3Checkpoint")


# ============================================================================
# ENUMS & EXCEPTIONS
# ============================================================================

class CheckpointTriggerMode(Enum):
    """Execution trigger modes for capturing checkpoints."""
    STEPS = "STEPS"
    TOOL_INVOCATION = "TOOL_INVOCATION"
    MANUAL = "MANUAL"


class CompressionType(Enum):
    """Supported payload compression formats."""
    NONE = "none"
    GZIP = "gzip"


class CheckpointError(Exception):
    """Base exception for all checkpoint-related operations."""
    pass


class CheckpointCorrupted(CheckpointError):
    """Raised when SHA-256 checksum or binary integrity verification fails."""
    pass


class CheckpointNotFound(CheckpointError):
    """Raised when a requested checkpoint ID does not exist in storage."""
    pass


class CheckpointStorageError(CheckpointError):
    """Raised when an underlying I/O or persistence operation fails."""
    pass


class CheckpointValidationError(CheckpointError):
    """Raised when snapshot attributes or schema structure validation fails."""
    pass


# ============================================================================
# DOMAIN MODELS & CONFIGURATION
# ============================================================================

@dataclass(frozen=True)
class ExecutionSnapshot:
    """Immutable execution snapshot capturing an agent's complete state at a given moment."""
    checkpoint_id: str
    agent_name: str
    agent_role: str
    timestamp: float
    query: str
    reasoning_so_far: Sequence[str]
    current_plan: Optional[str]
    tool_history: Sequence[Dict[str, Any]]
    retrieval_history: Sequence[Dict[str, Any]]
    memory_state: Dict[str, Any]
    context_window: Sequence[Dict[str, Any]]
    generated_response: Optional[str]
    token_usage: Dict[str, int]
    latency: float
    step_number: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert immutable snapshot to standard JSON-serializable dictionary."""
        return {
            "checkpoint_id": self.checkpoint_id,
            "agent_name": self.agent_name,
            "agent_role": self.agent_role,
            "timestamp": self.timestamp,
            "query": self.query,
            "reasoning_so_far": list(self.reasoning_so_far),
            "current_plan": self.current_plan,
            "tool_history": [dict(t) for t in self.tool_history],
            "retrieval_history": [dict(r) for r in self.retrieval_history],
            "memory_state": dict(self.memory_state),
            "context_window": [dict(c) for c in self.context_window],
            "generated_response": self.generated_response,
            "token_usage": dict(self.token_usage),
            "latency": float(self.latency),
            "step_number": int(self.step_number),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionSnapshot":
        """Construct an ExecutionSnapshot instance from a standard dictionary."""
        return cls(
            checkpoint_id=str(data["checkpoint_id"]),
            agent_name=str(data["agent_name"]),
            agent_role=str(data["agent_role"]),
            timestamp=float(data["timestamp"]),
            query=str(data["query"]),
            reasoning_so_far=tuple(data.get("reasoning_so_far", [])),
            current_plan=data.get("current_plan"),
            tool_history=tuple(dict(t) for t in data.get("tool_history", [])),
            retrieval_history=tuple(dict(r) for r in data.get("retrieval_history", [])),
            memory_state=dict(data.get("memory_state", {})),
            context_window=tuple(dict(c) for c in data.get("context_window", [])),
            generated_response=data.get("generated_response"),
            token_usage=dict(data.get("token_usage", {})),
            latency=float(data.get("latency", 0.0)),
            step_number=int(data.get("step_number", 0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadata tracking creation parameters, parent lineage, integrity hash, and location."""
    creation_time: float
    execution_id: str
    parent_checkpoint: Optional[str]
    checksum: str
    compression: str
    storage_location: str
    schema_version: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata instance to a dictionary."""
        return {
            "creation_time": self.creation_time,
            "execution_id": self.execution_id,
            "parent_checkpoint": self.parent_checkpoint,
            "checksum": self.checksum,
            "compression": self.compression,
            "storage_location": self.storage_location,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointMetadata":
        """Construct CheckpointMetadata from dictionary representation."""
        return cls(
            creation_time=float(data["creation_time"]),
            execution_id=str(data["execution_id"]),
            parent_checkpoint=data.get("parent_checkpoint"),
            checksum=str(data["checksum"]),
            compression=str(data.get("compression", "none")),
            storage_location=str(data.get("storage_location", "")),
            schema_version=str(data.get("schema_version", "1.0.0")),
        )


@dataclass
class CheckpointConfig:
    """Configuration specification for the checkpoint management engine."""
    checkpoint_interval: int = 1
    max_checkpoints: int = 10
    compress_old: bool = False
    enable_disk_storage: bool = True
    enable_memory_storage: bool = True
    enable_hash_validation: bool = True
    enable_replay: bool = True
    enable_versioning: bool = True
    trigger_mode: CheckpointTriggerMode = CheckpointTriggerMode.STEPS
    schema_version: str = "1.0.0"
    storage_dir: str = "./checkpoints"
    serializer_type: str = "json"


# ============================================================================
# EVENTS & OBSERVER PATTERN
# ============================================================================

@dataclass(frozen=True)
class CheckpointEvent:
    """Base event payload for observer notifications."""
    checkpoint_id: str
    execution_id: str
    timestamp: float = field(default_factory=time.time)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointCreated(CheckpointEvent):
    """Emitted when a new checkpoint is successfully created and persisted."""
    pass


@dataclass(frozen=True)
class CheckpointDeleted(CheckpointEvent):
    """Emitted when a checkpoint is pruned or manually deleted."""
    pass


@dataclass(frozen=True)
class CheckpointRestored(CheckpointEvent):
    """Emitted when a rollback returns a past snapshot."""
    pass


@dataclass(frozen=True)
class CheckpointCompressed(CheckpointEvent):
    """Emitted when an existing checkpoint payload is compressed."""
    pass


@dataclass(frozen=True)
class CheckpointLoaded(CheckpointEvent):
    """Emitted when a checkpoint is retrieved and validated from store."""
    pass


ObserverCallback = Callable[[CheckpointEvent], Union[None, Awaitable[None]]]


# ============================================================================
# SERIALIZATION ABSTRACTION
# ============================================================================

class CheckpointSerializer(ABC):
    """Abstract interface for snapshot serialization and deserialization."""

    @abstractmethod
    def serialize(self, snapshot: ExecutionSnapshot) -> bytes:
        """Serialize snapshot instance into binary data."""
        pass

    @abstractmethod
    def deserialize(self, data: bytes) -> ExecutionSnapshot:
        """Deserialize binary data back into an ExecutionSnapshot instance."""
        pass


class JSONSerializer(CheckpointSerializer):
    """JSON serialization implementation."""

    def serialize(self, snapshot: ExecutionSnapshot) -> bytes:
        try:
            dict_data = snapshot.to_dict()
            return json.dumps(dict_data, indent=None, sort_keys=True).encode("utf-8")
        except Exception as e:
            raise CheckpointValidationError(f"Failed to serialize snapshot to JSON: {e}") from e

    def deserialize(self, data: bytes) -> ExecutionSnapshot:
        try:
            dict_data = json.loads(data.decode("utf-8"))
            return ExecutionSnapshot.from_dict(dict_data)
        except Exception as e:
            raise CheckpointValidationError(f"Failed to deserialize snapshot from JSON: {e}") from e


class MessagePackSerializer(CheckpointSerializer):
    """MessagePack serialization implementation with standard JSON fallback."""

    def serialize(self, snapshot: ExecutionSnapshot) -> bytes:
        try:
            dict_data = snapshot.to_dict()
            if msgpack is not None:
                return msgpack.packb(dict_data, use_bin_type=True)
            return json.dumps(dict_data, sort_keys=True).encode("utf-8")
        except Exception as e:
            raise CheckpointValidationError(f"Failed to serialize snapshot to MessagePack: {e}") from e

    def deserialize(self, data: bytes) -> ExecutionSnapshot:
        try:
            if msgpack is not None:
                dict_data = msgpack.unpackb(data, raw=False)
            else:
                dict_data = json.loads(data.decode("utf-8"))
            return ExecutionSnapshot.from_dict(dict_data)
        except Exception as e:
            raise CheckpointValidationError(f"Failed to deserialize snapshot from MessagePack: {e}") from e


# ============================================================================
# RETENTION POLICIES
# ============================================================================

class CheckpointPolicy(ABC):
    """Abstract policy interface for deciding which checkpoints to prune."""

    @abstractmethod
    def select_for_deletion(self, metadata_list: List[CheckpointMetadata]) -> List[CheckpointMetadata]:
        """Return a list of metadata entries selected for pruning/deletion."""
        pass


class KeepLastN(CheckpointPolicy):
    """Retains the most recent N checkpoints per execution ID."""

    def __init__(self, n: int = 5):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n

    def select_for_deletion(self, metadata_list: List[CheckpointMetadata]) -> List[CheckpointMetadata]:
        sorted_meta = sorted(metadata_list, key=lambda m: m.creation_time)
        if len(sorted_meta) <= self.n:
            return []
        return sorted_meta[:-self.n]


class KeepEveryNth(CheckpointPolicy):
    """Retains every Nth checkpoint plus the latest checkpoint."""

    def __init__(self, n: int = 2):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n

    def select_for_deletion(self, metadata_list: List[CheckpointMetadata]) -> List[CheckpointMetadata]:
        sorted_meta = sorted(metadata_list, key=lambda m: m.creation_time)
        if not sorted_meta:
            return []
        to_delete = []
        total = len(sorted_meta)
        for i, meta in enumerate(sorted_meta):
            if i == total - 1:
                continue  # Preserve the latest checkpoint always
            if (i + 1) % self.n != 0:
                to_delete.append(meta)
        return to_delete


class KeepCriticalOnly(CheckpointPolicy):
    """Retains checkpoints explicitly marked critical or parented with critical tags."""

    def __init__(self, is_critical_fn: Optional[Callable[[CheckpointMetadata], bool]] = None):
        self.is_critical_fn = is_critical_fn

    def select_for_deletion(self, metadata_list: List[CheckpointMetadata]) -> List[CheckpointMetadata]:
        sorted_meta = sorted(metadata_list, key=lambda m: m.creation_time)
        if not sorted_meta:
            return []
        to_delete = []
        total = len(sorted_meta)
        for i, meta in enumerate(sorted_meta):
            if i == total - 1:
                continue
            is_critical = False
            if self.is_critical_fn:
                is_critical = self.is_critical_fn(meta)
            elif meta.parent_checkpoint and "critical" in meta.parent_checkpoint.lower():
                is_critical = True
            
            if not is_critical:
                to_delete.append(meta)
        return to_delete


# ============================================================================
# STORAGE ENGINE ABSTRACTION & IMPLEMENTATIONS
# ============================================================================

class CheckpointStore(ABC):
    """Abstract asynchronous storage engine interface for execution checkpoints."""

    @abstractmethod
    async def save(self, checkpoint_id: str, data: bytes, metadata: CheckpointMetadata) -> None:
        """Persist payload bytes and metadata for given checkpoint ID."""
        pass

    @abstractmethod
    async def load(self, checkpoint_id: str) -> Tuple[bytes, CheckpointMetadata]:
        """Load raw payload bytes and metadata by checkpoint ID."""
        pass

    @abstractmethod
    async def delete(self, checkpoint_id: str) -> None:
        """Delete checkpoint payload and metadata for given ID."""
        pass

    @abstractmethod
    async def list(self, execution_id: Optional[str] = None) -> List[CheckpointMetadata]:
        """List metadata for stored checkpoints, optionally filtered by execution ID."""
        pass

    @abstractmethod
    async def latest(self, execution_id: Optional[str] = None) -> Optional[Tuple[bytes, CheckpointMetadata]]:
        """Retrieve latest raw payload bytes and metadata for an execution ID."""
        pass


class InMemoryStore(CheckpointStore):
    """Thread-safe, ephemeral in-memory checkpoint store for high-speed execution."""

    def __init__(self):
        self._payloads: Dict[str, bytes] = {}
        self._metadata: Dict[str, CheckpointMetadata] = {}
        self._lock = asyncio.Lock()

    async def save(self, checkpoint_id: str, data: bytes, metadata: CheckpointMetadata) -> None:
        async with self._lock:
            self._payloads[checkpoint_id] = data
            self._metadata[checkpoint_id] = metadata

    async def load(self, checkpoint_id: str) -> Tuple[bytes, CheckpointMetadata]:
        async with self._lock:
            if checkpoint_id not in self._payloads:
                raise CheckpointNotFound(f"Checkpoint '{checkpoint_id}' not found in InMemoryStore.")
            return self._payloads[checkpoint_id], self._metadata[checkpoint_id]

    async def delete(self, checkpoint_id: str) -> None:
        async with self._lock:
            if checkpoint_id not in self._payloads:
                raise CheckpointNotFound(f"Checkpoint '{checkpoint_id}' not found in InMemoryStore.")
            del self._payloads[checkpoint_id]
            del self._metadata[checkpoint_id]

    async def list(self, execution_id: Optional[str] = None) -> List[CheckpointMetadata]:
        async with self._lock:
            metas = list(self._metadata.values())
            if execution_id is not None:
                metas = [m for m in metas if m.execution_id == execution_id]
            return sorted(metas, key=lambda m: m.creation_time)

    async def latest(self, execution_id: Optional[str] = None) -> Optional[Tuple[bytes, CheckpointMetadata]]:
        async with self._lock:
            metas = list(self._metadata.values())
            if execution_id is not None:
                metas = [m for m in metas if m.execution_id == execution_id]
            if not metas:
                return None
            latest_meta = max(metas, key=lambda m: m.creation_time)
            cid = [k for k, v in self._metadata.items() if v == latest_meta][0]
            return self._payloads[cid], latest_meta


class FileStore(CheckpointStore):
    """Asynchronous disk-backed checkpoint storage engine supporting transparent gzip compression."""

    def __init__(self, base_directory: Union[str, Path]):
        self.base_dir = Path(base_directory)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _get_paths(self, checkpoint_id: str) -> Tuple[Path, Path]:
        payload_path = self.base_dir / f"{checkpoint_id}.chk"
        meta_path = self.base_dir / f"{checkpoint_id}.meta.json"
        return payload_path, meta_path

    async def save(self, checkpoint_id: str, data: bytes, metadata: CheckpointMetadata) -> None:
        async with self._lock:
            payload_path, meta_path = self._get_paths(checkpoint_id)
            final_data = data
            if metadata.compression == CompressionType.GZIP.value:
                final_data = gzip.compress(data)

            def _write_files():
                try:
                    payload_path.write_bytes(final_data)
                    meta_dict = metadata.to_dict()
                    meta_dict["storage_location"] = str(payload_path.absolute())
                    meta_path.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
                except Exception as e:
                    raise CheckpointStorageError(f"Failed to save checkpoint '{checkpoint_id}' to file: {e}") from e

            await asyncio.to_thread(_write_files)

    async def load(self, checkpoint_id: str) -> Tuple[bytes, CheckpointMetadata]:
        async with self._lock:
            payload_path, meta_path = self._get_paths(checkpoint_id)
            if not payload_path.exists() or not meta_path.exists():
                raise CheckpointNotFound(f"Checkpoint '{checkpoint_id}' not found on disk.")

            def _read_files() -> Tuple[bytes, CheckpointMetadata]:
                try:
                    meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
                    metadata = CheckpointMetadata.from_dict(meta_dict)
                    raw_bytes = payload_path.read_bytes()
                    if metadata.compression == CompressionType.GZIP.value:
                        raw_bytes = gzip.decompress(raw_bytes)
                    return raw_bytes, metadata
                except CheckpointError:
                    raise
                except Exception as e:
                    raise CheckpointStorageError(f"Failed to read checkpoint '{checkpoint_id}' from file: {e}") from e

            return await asyncio.to_thread(_read_files)

    async def delete(self, checkpoint_id: str) -> None:
        async with self._lock:
            payload_path, meta_path = self._get_paths(checkpoint_id)
            if not payload_path.exists() and not meta_path.exists():
                raise CheckpointNotFound(f"Checkpoint '{checkpoint_id}' not found on disk to delete.")

            def _unlink():
                if payload_path.exists():
                    payload_path.unlink()
                if meta_path.exists():
                    meta_path.unlink()

            await asyncio.to_thread(_unlink)

    async def list(self, execution_id: Optional[str] = None) -> List[CheckpointMetadata]:
        async with self._lock:
            def _scan() -> List[CheckpointMetadata]:
                metas = []
                for meta_file in self.base_dir.glob("*.meta.json"):
                    try:
                        meta_dict = json.loads(meta_file.read_text(encoding="utf-8"))
                        meta = CheckpointMetadata.from_dict(meta_dict)
                        if execution_id is None or meta.execution_id == execution_id:
                            metas.append(meta)
                    except Exception as e:
                        logger.warning(f"Failed to parse checkpoint metadata file {meta_file}: {e}")
                return sorted(metas, key=lambda m: m.creation_time)

            return await asyncio.to_thread(_scan)

    async def latest(self, execution_id: Optional[str] = None) -> Optional[Tuple[bytes, CheckpointMetadata]]:
        metas = await self.list(execution_id=execution_id)
        if not metas:
            return None
        latest_meta = metas[-1]
        cid = Path(latest_meta.storage_location).stem
        return await self.load(cid)


# ============================================================================
# REPLAY ENGINE
# ============================================================================

class CheckpointReplay:
    """Sequential navigation engine for inspecting chronological snapshot execution sequences."""

    def __init__(self, snapshots: Sequence[ExecutionSnapshot]):
        self._snapshots = sorted(list(snapshots), key=lambda s: (s.step_number, s.timestamp))
        self._index = 0 if self._snapshots else -1

    @property
    def total_steps(self) -> int:
        """Total number of snapshots in replay buffer."""
        return len(self._snapshots)

    @property
    def current_index(self) -> int:
        """Current cursor position index."""
        return self._index

    def current(self) -> Optional[ExecutionSnapshot]:
        """Return snapshot at current replay cursor position."""
        if 0 <= self._index < len(self._snapshots):
            return self._snapshots[self._index]
        return None

    def first(self) -> Optional[ExecutionSnapshot]:
        """Position cursor at first snapshot and return it."""
        if not self._snapshots:
            return None
        self._index = 0
        return self._snapshots[0]

    def last(self) -> Optional[ExecutionSnapshot]:
        """Position cursor at final snapshot and return it."""
        if not self._snapshots:
            return None
        self._index = len(self._snapshots) - 1
        return self._snapshots[-1]

    def next(self) -> Optional[ExecutionSnapshot]:
        """Advance cursor to next snapshot and return it."""
        if self._index < len(self._snapshots) - 1:
            self._index += 1
            return self._snapshots[self._index]
        return None

    def previous(self) -> Optional[ExecutionSnapshot]:
        """Rewind cursor to previous snapshot and return it."""
        if self._index > 0:
            self._index -= 1
            return self._snapshots[self._index]
        return None

    def iterate(self) -> Iterator[ExecutionSnapshot]:
        """Return iterator over chronological snapshots."""
        return iter(self._snapshots)


# ============================================================================
# MAIN CHECKPOINT MANAGER ORCHESTRATOR
# ============================================================================

class CheckpointManager:
    """
    Primary orchestrator for multi-agent execution checkpointing.
    
    Provides thread-safe, asynchronous state snapshot capture, retention pruning,
    rollback retrieval, replay navigation, compression, and lifecycle observer events.
    """

    def __init__(
        self,
        config: Optional[CheckpointConfig] = None,
        store: Optional[CheckpointStore] = None,
        policy: Optional[CheckpointPolicy] = None,
        serializer: Optional[CheckpointSerializer] = None,
    ):
        self.config = config or CheckpointConfig()
        
        # Dependency Injection with intelligent defaults
        if store is not None:
            self.store = store
        elif self.config.enable_disk_storage:
            self.store = FileStore(self.config.storage_dir)
        else:
            self.store = InMemoryStore()

        self.policy = policy or KeepLastN(self.config.max_checkpoints)

        if serializer is not None:
            self.serializer = serializer
        elif self.config.serializer_type.lower() == "msgpack":
            self.serializer = MessagePackSerializer()
        else:
            self.serializer = JSONSerializer()

        self._observers: List[ObserverCallback] = []
        self._lock = asyncio.Lock()

    def add_observer(self, callback: ObserverCallback) -> None:
        """Register a callback to receive lifecycle events."""
        if callback not in self._observers:
            self._observers.append(callback)

    def remove_observer(self, callback: ObserverCallback) -> None:
        """Unregister a lifecycle observer callback."""
        if callback in self._observers:
            self._observers.remove(callback)

    async def _notify(self, event: CheckpointEvent) -> None:
        """Dispatch lifecycle event to all registered observers."""
        for cb in self._observers:
            try:
                res = cb(event)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"Observer callback error for event {event}: {e}")

    def _extract_checkpoint_id(self, meta: CheckpointMetadata) -> str:
        """Extract exact checkpoint ID from metadata storage location."""
        if "://" in meta.storage_location:
            return meta.storage_location.rsplit("://", 1)[-1]
        path = Path(meta.storage_location)
        return path.stem if path.name else meta.checksum[:12]

    def should_checkpoint(self, trigger_mode: CheckpointTriggerMode, step_number: int) -> bool:
        """Determine if a checkpoint should be captured given trigger mode and step count."""
        if self.config.trigger_mode == CheckpointTriggerMode.MANUAL:
            return trigger_mode == CheckpointTriggerMode.MANUAL
        if self.config.trigger_mode == CheckpointTriggerMode.TOOL_INVOCATION:
            return trigger_mode == CheckpointTriggerMode.TOOL_INVOCATION
        if self.config.trigger_mode == CheckpointTriggerMode.STEPS:
            if trigger_mode == CheckpointTriggerMode.STEPS:
                return step_number > 0 and (step_number % self.config.checkpoint_interval == 0)
        return True

    async def create_snapshot(
        self,
        agent_name: str,
        agent_role: str,
        query: str,
        reasoning_so_far: Sequence[str],
        current_plan: Optional[str] = None,
        tool_history: Optional[Sequence[Dict[str, Any]]] = None,
        retrieval_history: Optional[Sequence[Dict[str, Any]]] = None,
        memory_state: Optional[Dict[str, Any]] = None,
        context_window: Optional[Sequence[Dict[str, Any]]] = None,
        generated_response: Optional[str] = None,
        token_usage: Optional[Dict[str, int]] = None,
        latency: float = 0.0,
        step_number: int = 0,
        execution_id: Optional[str] = None,
        parent_checkpoint: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ExecutionSnapshot:
        """Create, serialize, hash-validate, and persist an immutable execution snapshot."""
        async with self._lock:
            checkpoint_id = f"chk_{uuid.uuid4().hex[:12]}"
            exec_id = execution_id or f"exec_{agent_name}"
            now = time.time()

            snapshot = ExecutionSnapshot(
                checkpoint_id=checkpoint_id,
                agent_name=agent_name,
                agent_role=agent_role,
                timestamp=now,
                query=query,
                reasoning_so_far=tuple(reasoning_so_far),
                current_plan=current_plan,
                tool_history=tuple(tool_history or []),
                retrieval_history=tuple(retrieval_history or []),
                memory_state=dict(memory_state or {}),
                context_window=tuple(context_window or []),
                generated_response=generated_response,
                token_usage=dict(token_usage or {}),
                latency=latency,
                step_number=step_number,
                metadata=dict(metadata or {}),
            )

            serialized_bytes = self.serializer.serialize(snapshot)
            checksum = hashlib.sha256(serialized_bytes).hexdigest()

            chk_metadata = CheckpointMetadata(
                creation_time=now,
                execution_id=exec_id,
                parent_checkpoint=parent_checkpoint,
                checksum=checksum,
                compression=CompressionType.NONE.value,
                storage_location=f"store://{checkpoint_id}",
                schema_version=self.config.schema_version,
            )

            await self.store.save(checkpoint_id, serialized_bytes, chk_metadata)
            logger.info(f"Created checkpoint '{checkpoint_id}' for execution '{exec_id}' (Step {step_number}).")

            event = CheckpointCreated(
                checkpoint_id=checkpoint_id,
                execution_id=exec_id,
                details={"step_number": step_number, "agent_name": agent_name},
            )
            await self._notify(event)

            # Apply retention pruning
            await self._apply_retention_policy(exec_id)

            # Compress old checkpoints if enabled
            if self.config.compress_old:
                await self._compress_older_checkpoints(exec_id)

            return snapshot

    async def load(self, checkpoint_id: str) -> ExecutionSnapshot:
        """Load and return snapshot by checkpoint ID, verifying SHA-256 integrity."""
        raw_bytes, metadata = await self.store.load(checkpoint_id)

        if self.config.enable_hash_validation:
            computed_checksum = hashlib.sha256(raw_bytes).hexdigest()
            if computed_checksum != metadata.checksum:
                logger.error(f"Checksum mismatch for checkpoint '{checkpoint_id}'. Expected {metadata.checksum}, calculated {computed_checksum}.")
                raise CheckpointCorrupted(f"SHA-256 checksum corruption in checkpoint '{checkpoint_id}'.")

        if self.config.enable_versioning:
            if metadata.schema_version != self.config.schema_version:
                logger.warning(f"Schema version mismatch in checkpoint '{checkpoint_id}': got '{metadata.schema_version}', expected '{self.config.schema_version}'.")

        snapshot = self.serializer.deserialize(raw_bytes)
        logger.info(f"Successfully loaded checkpoint '{checkpoint_id}'.")

        await self._notify(CheckpointLoaded(checkpoint_id=checkpoint_id, execution_id=metadata.execution_id))
        return snapshot

    async def latest(self, execution_id: Optional[str] = None) -> Optional[ExecutionSnapshot]:
        """Retrieve latest execution snapshot for given execution ID."""
        tuple_data = await self.store.latest(execution_id=execution_id)
        if tuple_data is None:
            return None
        raw_bytes, metadata = tuple_data
        
        if self.config.enable_hash_validation:
            computed = hashlib.sha256(raw_bytes).hexdigest()
            if computed != metadata.checksum:
                raise CheckpointCorrupted(f"SHA-256 corruption in latest checkpoint for '{execution_id}'.")

        return self.serializer.deserialize(raw_bytes)

    async def rollback(self, checkpoint_id: str) -> ExecutionSnapshot:
        """
        Retrieve a snapshot for rollback.
        
        Note: Does NOT mutate active runtime execution state; controller logic handles recovery.
        """
        snapshot = await self.load(checkpoint_id)
        logger.info(f"Rollback snapshot '{checkpoint_id}' retrieved for agent '{snapshot.agent_name}'.")

        await self._notify(
            CheckpointRestored(
                checkpoint_id=checkpoint_id,
                execution_id=f"exec_{snapshot.agent_name}",
                details={"agent_name": snapshot.agent_name, "step_number": snapshot.step_number},
            )
        )
        return snapshot

    async def replay(self, execution_id: str) -> CheckpointReplay:
        """Construct a CheckpointReplay engine over all snapshots for an execution ID."""
        metas = await self.store.list(execution_id=execution_id)
        snapshots = []
        for m in metas:
            cid = self._extract_checkpoint_id(m)
            try:
                snap = await self.load(cid)
                snapshots.append(snap)
            except Exception as e:
                logger.warning(f"Replay skipped unloadable checkpoint '{cid}': {e}")

        return CheckpointReplay(snapshots)

    async def delete(self, checkpoint_id: str) -> None:
        """Delete a checkpoint from storage and emit CheckpointDeleted event."""
        async with self._lock:
            metas = await self.store.list()
            exec_id = "unknown"
            for m in metas:
                cid = self._extract_checkpoint_id(m)
                if cid == checkpoint_id:
                    exec_id = m.execution_id
                    break

            await self.store.delete(checkpoint_id)
            logger.info(f"Deleted checkpoint '{checkpoint_id}'.")
            await self._notify(CheckpointDeleted(checkpoint_id=checkpoint_id, execution_id=exec_id))

    async def list(self, execution_id: Optional[str] = None) -> List[CheckpointMetadata]:
        """List metadata for all checkpoints, optionally filtered by execution ID."""
        return await self.store.list(execution_id=execution_id)

    async def _apply_retention_policy(self, execution_id: str) -> List[str]:
        """Prune checkpoints matching deletion criteria of the configured policy."""
        metadata_list = await self.store.list(execution_id=execution_id)
        to_delete = self.policy.select_for_deletion(metadata_list)
        deleted_ids = []
        for meta in to_delete:
            cid = self._extract_checkpoint_id(meta)
            try:
                await self.store.delete(cid)
                deleted_ids.append(cid)
                logger.info(f"Pruned old checkpoint '{cid}' under retention policy.")
                await self._notify(CheckpointDeleted(checkpoint_id=cid, execution_id=execution_id, details={"reason": "retention_pruning"}))
            except Exception as e:
                logger.warning(f"Failed to prune checkpoint '{cid}': {e}")
        return deleted_ids

    async def _compress_older_checkpoints(self, execution_id: str) -> None:
        """Compress non-latest checkpoints to gzip if compress_old is enabled."""
        metas = await self.store.list(execution_id=execution_id)
        if len(metas) <= 1:
            return

        sorted_metas = sorted(metas, key=lambda m: m.creation_time)
        older_metas = sorted_metas[:-1]  # Keep latest uncompressed

        for meta in older_metas:
            if meta.compression == CompressionType.NONE.value:
                cid = self._extract_checkpoint_id(meta)
                try:
                    raw_bytes, old_meta = await self.store.load(cid)
                    new_meta = CheckpointMetadata(
                        creation_time=old_meta.creation_time,
                        execution_id=old_meta.execution_id,
                        parent_checkpoint=old_meta.parent_checkpoint,
                        checksum=old_meta.checksum,
                        compression=CompressionType.GZIP.value,
                        storage_location=old_meta.storage_location,
                        schema_version=old_meta.schema_version,
                    )
                    await self.store.save(cid, raw_bytes, new_meta)
                    logger.info(f"Compressed checkpoint '{cid}' to GZIP.")
                    await self._notify(CheckpointCompressed(checkpoint_id=cid, execution_id=execution_id))
                except Exception as e:
                    logger.warning(f"Failed to compress checkpoint '{cid}': {e}")
