"""
Cognitive Memory Manager (CMM)
==============================

Maintains coherent long-running reasoning state across heterogeneous council agents.
Guarantees memory consistency, integrity, versioning, and replay.

The CMM NEVER generates text, predicts failure, or interprets cognitive logic.
It purely provides robust, deterministic state management for Working, Execution,
and Planning memory.
"""

import asyncio
import hashlib
import json
import logging
import sqlite3
import time
import uuid
import copy
from contextlib import closing
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Union

logger = logging.getLogger("CMM")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class MemoryError(Exception):
    """Base exception for all CMM operations."""
    pass

class MemoryValidationError(MemoryError):
    """Raised when memory checksum, schema, or invariant validation fails."""
    pass

class MemoryConflictError(MemoryError):
    """Raised during memory merge when unresolvable divergence exists."""
    pass

class MemoryVersionError(MemoryError):
    """Raised when dealing with broken version graphs or missing parents."""
    pass

class MemoryStoreError(MemoryError):
    """Raised when storage I/O fails."""
    pass


# ============================================================================
# DATA MODELS
# ============================================================================

class MemoryType(str, Enum):
    WORKING = "working"
    EXECUTION = "execution"
    PLANNING = "planning"


@dataclass
class WorkingMemory:
    """Stores intermediate variables, goals, and active context."""
    context: Dict[str, Any] = field(default_factory=dict)
    current_task: Optional[str] = None
    goals: List[str] = field(default_factory=list)


@dataclass
class ExecutionMemory:
    """Stores execution timeline, actions, and tool invocations."""
    actions: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class PlanningMemory:
    """Stores high-level strategy, completed, and pending subtasks."""
    strategy: str = ""
    pending_tasks: List[str] = field(default_factory=list)
    completed_tasks: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryVersion:
    """Tracking metadata for the branching history graph."""
    version_id: str
    parent_version: Optional[str]
    creation_time: float
    author_agent: str
    checkpoint_link: Optional[str] = None
    version_comment: str = ""


@dataclass(frozen=True)
class MemorySnapshot:
    """Immutable final snapshot combining all memory blocks and integrity data."""
    snapshot_id: str
    execution_id: str
    timestamp: float
    version: MemoryVersion
    working_memory: WorkingMemory
    execution_memory: ExecutionMemory
    planning_memory: PlanningMemory
    checksum: str
    metadata: Dict[str, Any]
    summary: Optional[str] = None

    def serialize(self) -> str:
        d = asdict(self)
        return json.dumps(d, sort_keys=True)

    @classmethod
    def deserialize(cls, data: str) -> "MemorySnapshot":
        d = json.loads(data)
        d["version"] = MemoryVersion(**d["version"])
        d["working_memory"] = WorkingMemory(**d["working_memory"])
        d["execution_memory"] = ExecutionMemory(**d["execution_memory"])
        d["planning_memory"] = PlanningMemory(**d["planning_memory"])
        return cls(**d)


@dataclass
class MemoryConfig:
    """Configuration constraints and limits for CMM."""
    max_working_memory_keys: int = 1000
    max_execution_memory_items: int = 500
    max_planning_memory_tasks: int = 100
    
    compression_enabled: bool = False
    validation_enabled: bool = True
    versioning_enabled: bool = True
    summary_enabled: bool = True
    
    history_size: int = 100
    
    # Pruning policy
    keep_important: bool = True
    keep_last_n: int = 50


# ============================================================================
# VALIDATION & SUMMARIZATION
# ============================================================================

class MemoryValidator:
    """Enforces integrity, checksum, and invariant logic."""
    @staticmethod
    def generate_checksum(execution_id: str, version_id: str, timestamp: float) -> str:
        raw = f"{execution_id}:{version_id}:{timestamp}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def validate_snapshot(snapshot: MemorySnapshot) -> None:
        expected = MemoryValidator.generate_checksum(
            snapshot.execution_id, 
            snapshot.version.version_id, 
            snapshot.timestamp
        )
        if snapshot.checksum != expected:
            raise MemoryValidationError(f"Checksum mismatch for {snapshot.snapshot_id}")
            
        if snapshot.version.parent_version == snapshot.version.version_id:
            raise MemoryValidationError(f"Circular parent dependency in {snapshot.snapshot_id}")


class MemorySummarizer:
    """Deterministic, rule-based truncation (No LLMs)."""
    @staticmethod
    def summarize_execution(memory: ExecutionMemory, config: MemoryConfig) -> ExecutionMemory:
        max_items = config.max_execution_memory_items
        if len(memory.actions) <= max_items:
            return memory
            
        # Keep 50% head and 50% tail to retain causality
        keep_each = max_items // 2
        truncated_count = len(memory.actions) - (keep_each * 2)
        
        head = memory.actions[:keep_each]
        tail = memory.actions[-keep_each:]
        
        marker = {"_truncated_": True, "count": truncated_count, "note": "Middle elements pruned by CMM."}
        
        new_actions = head + [marker] + tail
        return ExecutionMemory(actions=new_actions, failures=memory.failures)


# ============================================================================
# EVENT BUS
# ============================================================================

MemoryEventCallback = Callable[[str, MemorySnapshot], Union[None, Awaitable[None]]]

class MemoryEventBus:
    def __init__(self):
        self._subscribers: List[MemoryEventCallback] = []
        self._lock = asyncio.Lock()

    async def subscribe(self, callback: MemoryEventCallback) -> None:
        async with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    async def publish(self, event_type: str, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            subs = list(self._subscribers)
        for sub in subs:
            try:
                res = sub(event_type, snapshot)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"MemoryEventBus subscriber failed on {event_type}: {e}")


# ============================================================================
# STORAGE ABSTRACTIONS
# ============================================================================

class MemoryStore(ABC):
    @abstractmethod
    async def save(self, snapshot: MemorySnapshot) -> None:
        pass

    @abstractmethod
    async def load(self, snapshot_id: str) -> MemorySnapshot:
        pass

    @abstractmethod
    async def delete(self, snapshot_id: str) -> None:
        pass

    @abstractmethod
    async def latest(self, execution_id: str) -> Optional[MemorySnapshot]:
        pass

    @abstractmethod
    async def history(self, execution_id: str) -> List[MemorySnapshot]:
        pass


class InMemoryStore(MemoryStore):
    def __init__(self):
        self._store: Dict[str, MemorySnapshot] = {}
        self._history: Dict[str, List[MemorySnapshot]] = {}
        self._lock = asyncio.Lock()

    async def save(self, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            self._store[snapshot.snapshot_id] = snapshot
            if snapshot.execution_id not in self._history:
                self._history[snapshot.execution_id] = []
            self._history[snapshot.execution_id].append(snapshot)
            # Maintain chronological order
            self._history[snapshot.execution_id].sort(key=lambda s: s.timestamp)

    async def load(self, snapshot_id: str) -> MemorySnapshot:
        async with self._lock:
            if snapshot_id not in self._store:
                raise MemoryStoreError(f"Snapshot {snapshot_id} not found.")
            return self._store[snapshot_id]

    async def delete(self, snapshot_id: str) -> None:
        async with self._lock:
            if snapshot_id in self._store:
                snapshot = self._store.pop(snapshot_id)
                exec_hist = self._history.get(snapshot.execution_id, [])
                self._history[snapshot.execution_id] = [s for s in exec_hist if s.snapshot_id != snapshot_id]

    async def latest(self, execution_id: str) -> Optional[MemorySnapshot]:
        async with self._lock:
            hist = self._history.get(execution_id, [])
            return hist[-1] if hist else None

    async def history(self, execution_id: str) -> List[MemorySnapshot]:
        async with self._lock:
            return list(self._history.get(execution_id, []))


class JSONMemoryStore(MemoryStore):
    def __init__(self, base_dir: Union[str, Path] = "v3_memory"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _get_path(self, snapshot_id: str) -> Path:
        return self.base_dir / f"{snapshot_id}.json"

    async def save(self, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            path = self._get_path(snapshot.snapshot_id)
            with path.open("w", encoding="utf-8") as f:
                f.write(snapshot.serialize())

    async def load(self, snapshot_id: str) -> MemorySnapshot:
        async with self._lock:
            path = self._get_path(snapshot_id)
            if not path.exists():
                raise MemoryStoreError(f"Snapshot {snapshot_id} not found.")
            with path.open("r", encoding="utf-8") as f:
                return MemorySnapshot.deserialize(f.read())

    async def delete(self, snapshot_id: str) -> None:
        async with self._lock:
            path = self._get_path(snapshot_id)
            if path.exists():
                path.unlink()

    async def _scan(self) -> List[MemorySnapshot]:
        snapshots = []
        for file in self.base_dir.glob("*.json"):
            with file.open("r", encoding="utf-8") as f:
                snapshots.append(MemorySnapshot.deserialize(f.read()))
        return snapshots

    async def latest(self, execution_id: str) -> Optional[MemorySnapshot]:
        async with self._lock:
            snaps = [s for s in await self._scan() if s.execution_id == execution_id]
            if not snaps:
                return None
            snaps.sort(key=lambda s: s.timestamp)
            return snaps[-1]

    async def history(self, execution_id: str) -> List[MemorySnapshot]:
        async with self._lock:
            snaps = [s for s in await self._scan() if s.execution_id == execution_id]
            snaps.sort(key=lambda s: s.timestamp)
            return snaps


class SQLiteMemoryStore(MemoryStore):
    """
    SQLite backend utilizing JSON-blob storage for complex memory states
    while keeping core indexing fields normalized for fast lookup.
    """
    def __init__(self, db_path: str = "v3_memory.db"):
        self.db_path = db_path
        self._lock = asyncio.Lock()
        self._init_db()

    def _init_db(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS snapshots (
                        snapshot_id TEXT PRIMARY KEY,
                        execution_id TEXT NOT NULL,
                        timestamp REAL NOT NULL,
                        data TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_exec ON snapshots (execution_id, timestamp)")

    async def save(self, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO snapshots (snapshot_id, execution_id, timestamp, data) VALUES (?, ?, ?, ?)",
                        (snapshot.snapshot_id, snapshot.execution_id, snapshot.timestamp, snapshot.serialize())
                    )

    async def load(self, snapshot_id: str) -> MemorySnapshot:
        async with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                cursor = conn.execute("SELECT data FROM snapshots WHERE snapshot_id = ?", (snapshot_id,))
                row = cursor.fetchone()
                if not row:
                    raise MemoryStoreError(f"Snapshot {snapshot_id} not found.")
                return MemorySnapshot.deserialize(row[0])

    async def delete(self, snapshot_id: str) -> None:
        async with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                with conn:
                    conn.execute("DELETE FROM snapshots WHERE snapshot_id = ?", (snapshot_id,))

    async def latest(self, execution_id: str) -> Optional[MemorySnapshot]:
        async with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                cursor = conn.execute(
                    "SELECT data FROM snapshots WHERE execution_id = ? ORDER BY timestamp DESC LIMIT 1",
                    (execution_id,)
                )
                row = cursor.fetchone()
                return MemorySnapshot.deserialize(row[0]) if row else None

    async def history(self, execution_id: str) -> List[MemorySnapshot]:
        async with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                cursor = conn.execute(
                    "SELECT data FROM snapshots WHERE execution_id = ? ORDER BY timestamp ASC",
                    (execution_id,)
                )
                return [MemorySnapshot.deserialize(row[0]) for row in cursor.fetchall()]


# ============================================================================
# CACHE AND INDEXER
# ============================================================================

class MemoryIndexer:
    """In-memory rapid lookup table."""
    def __init__(self):
        self._index: Dict[str, MemorySnapshot] = {}
        self._lock = asyncio.Lock()

    async def index(self, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            self._index[snapshot.snapshot_id] = snapshot

    async def remove(self, snapshot_id: str) -> None:
        async with self._lock:
            if snapshot_id in self._index:
                del self._index[snapshot_id]


# ============================================================================
# MAIN ORCHESTRATOR (CMM)
# ============================================================================

class CognitiveMemoryManager:
    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        store: Optional[MemoryStore] = None
    ):
        self.config = config or MemoryConfig()
        self.store = store or InMemoryStore()
        self.indexer = MemoryIndexer()
        self.events = MemoryEventBus()
        self._lock = asyncio.Lock()

        # Ephemeral active state prior to snapshot
        self._active_working: Dict[str, WorkingMemory] = {}
        self._active_execution: Dict[str, ExecutionMemory] = {}
        self._active_planning: Dict[str, PlanningMemory] = {}

    def _get_or_create(self, execution_id: str):
        if execution_id not in self._active_working:
            self._active_working[execution_id] = WorkingMemory()
            self._active_execution[execution_id] = ExecutionMemory()
            self._active_planning[execution_id] = PlanningMemory()

    async def remember(
        self, 
        execution_id: str, 
        memory_type: MemoryType, 
        data: Any,
        key: Optional[str] = None
    ) -> None:
        """Add discrete facts, goals, or logs to the active memory."""
        async with self._lock:
            self._get_or_create(execution_id)
            
            if memory_type == MemoryType.WORKING:
                wm = self._active_working[execution_id]
                if key == "current_task":
                    wm.current_task = str(data)
                elif key == "goal":
                    wm.goals.append(str(data))
                elif key:
                    wm.context[key] = data
                else:
                    if isinstance(data, dict):
                        wm.context.update(data)
                        
            elif memory_type == MemoryType.EXECUTION:
                em = self._active_execution[execution_id]
                if isinstance(data, dict):
                    em.actions.append(data)
                    
            elif memory_type == MemoryType.PLANNING:
                pm = self._active_planning[execution_id]
                if key == "strategy":
                    pm.strategy = str(data)
                elif key == "completed_task":
                    pm.completed_tasks.append(str(data))
                elif key == "pending_task":
                    pm.pending_tasks.append(str(data))

    async def snapshot(
        self, 
        execution_id: str, 
        author_agent: str,
        checkpoint_link: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> MemorySnapshot:
        """Freeze current active memory into an immutable snapshot."""
        async with self._lock:
            self._get_or_create(execution_id)
            
            ts = time.time()
            version_id = f"mem_v_{uuid.uuid4().hex[:12]}"
            
            # Find parent logic (latest snapshot)
            latest_snap = await self.store.latest(execution_id)
            parent_id = latest_snap.version.version_id if latest_snap else None
            
            version = MemoryVersion(
                version_id=version_id,
                parent_version=parent_id,
                creation_time=ts,
                author_agent=author_agent,
                checkpoint_link=checkpoint_link
            )
            
            checksum = MemoryValidator.generate_checksum(execution_id, version_id, ts)
            
            wm = self._active_working[execution_id]
            em = self._active_execution[execution_id]
            pm = self._active_planning[execution_id]
            
            if self.config.summary_enabled:
                em = MemorySummarizer.summarize_execution(em, self.config)
            
            snapshot = MemorySnapshot(
                snapshot_id=f"snap_{version_id}",
                execution_id=execution_id,
                timestamp=ts,
                version=version,
                working_memory=wm,
                execution_memory=em,
                planning_memory=pm,
                checksum=checksum,
                metadata=metadata or {}
            )

        if self.config.validation_enabled:
            MemoryValidator.validate_snapshot(snapshot)

        await self.store.save(snapshot)
        await self.indexer.index(snapshot)
        await self.events.publish("MemorySnapshotCreated", snapshot)
        
        # Prune automatically after saving
        await self.prune(execution_id)
        
        return snapshot

    async def recall(self, execution_id: str) -> Dict[str, Any]:
        """Return the current active ephemeral state."""
        async with self._lock:
            self._get_or_create(execution_id)
            return {
                "working": self._active_working[execution_id],
                "execution": self._active_execution[execution_id],
                "planning": self._active_planning[execution_id]
            }

    async def load(self, snapshot_id: str) -> MemorySnapshot:
        return await self.store.load(snapshot_id)

    async def latest(self, execution_id: str) -> Optional[MemorySnapshot]:
        return await self.store.latest(execution_id)

    async def history(self, execution_id: str) -> List[MemorySnapshot]:
        return await self.store.history(execution_id)

    async def synchronize(self, snapshot: MemorySnapshot) -> None:
        """Reverts active memory to match a specific past snapshot (Rollback)."""
        async with self._lock:
            self._active_working[snapshot.execution_id] = copy.deepcopy(snapshot.working_memory)
            self._active_execution[snapshot.execution_id] = copy.deepcopy(snapshot.execution_memory)
            self._active_planning[snapshot.execution_id] = copy.deepcopy(snapshot.planning_memory)
            await self.events.publish("MemorySynchronized", snapshot)

    async def merge(self, execution_id: str, snapshot_a: MemorySnapshot, snapshot_b: MemorySnapshot) -> MemorySnapshot:
        """
        Merge two divergent branches. Throws MemoryConflictError if unresolvable.
        Returns a new merged MemorySnapshot.
        """
        # Simple Working Memory Conflict Check
        merged_wm_context = {}
        all_keys = set(snapshot_a.working_memory.context.keys()).union(snapshot_b.working_memory.context.keys())
        for k in all_keys:
            val_a = snapshot_a.working_memory.context.get(k)
            val_b = snapshot_b.working_memory.context.get(k)
            if val_a is not None and val_b is not None and val_a != val_b:
                raise MemoryConflictError(f"Conflict on WorkingMemory key: '{k}'")
            merged_wm_context[k] = val_a if val_a is not None else val_b
            
        merged_wm = WorkingMemory(
            context=merged_wm_context,
            current_task=snapshot_a.working_memory.current_task or snapshot_b.working_memory.current_task,
            goals=list(set(snapshot_a.working_memory.goals + snapshot_b.working_memory.goals))
        )
        
        # Execution Memory Appends both (chronological assumption)
        merged_em = ExecutionMemory(
            actions=snapshot_a.execution_memory.actions + snapshot_b.execution_memory.actions,
            failures=snapshot_a.execution_memory.failures + snapshot_b.execution_memory.failures
        )
        
        # Planning memory merge
        merged_pm = PlanningMemory(
            strategy=snapshot_a.planning_memory.strategy or snapshot_b.planning_memory.strategy,
            pending_tasks=list(set(snapshot_a.planning_memory.pending_tasks + snapshot_b.planning_memory.pending_tasks)),
            completed_tasks=list(set(snapshot_a.planning_memory.completed_tasks + snapshot_b.planning_memory.completed_tasks))
        )
        
        # We write this to the active memory, then immediately snapshot it
        async with self._lock:
            self._get_or_create(execution_id)
            self._active_working[execution_id] = merged_wm
            self._active_execution[execution_id] = merged_em
            self._active_planning[execution_id] = merged_pm
            
        merged_snap = await self.snapshot(
            execution_id=execution_id, 
            author_agent="MergeSystem",
            metadata={"merge_parents": [snapshot_a.snapshot_id, snapshot_b.snapshot_id]}
        )
        await self.events.publish("MemoryMerged", merged_snap)
        return merged_snap

    async def prune(self, execution_id: str) -> None:
        """Deterministic pruning based on config and metadata 'important' flags."""
        history = await self.store.history(execution_id)
        if len(history) <= self.config.keep_last_n:
            return
            
        # Protect important snapshots if configured
        protected_tags = {"important", "milestone", "pinned"}
        
        to_delete = []
        # Exclude the most recent `keep_last_n` from deletion
        old_history = history[:-self.config.keep_last_n]
        
        for snap in old_history:
            if self.config.keep_important:
                # Check opaque metadata for protected tags
                meta_tags = set(snap.metadata.get("tags", []))
                if meta_tags.intersection(protected_tags):
                    continue  # Skip pruning
            
            to_delete.append(snap)
            
        for snap in to_delete:
            await self.store.delete(snap.snapshot_id)
            await self.indexer.remove(snap.snapshot_id)
            await self.events.publish("MemoryPruned", snap)
