"""
Unit tests for V3 Checkpoint Management System
================================================
"""

import asyncio
from pathlib import Path
import tempfile
import pytest

from V3.checkpoint import (
    CheckpointConfig,
    CheckpointCorrupted,
    CheckpointCreated,
    CheckpointDeleted,
    CheckpointError,
    CheckpointEvent,
    CheckpointLoaded,
    CheckpointManager,
    CheckpointNotFound,
    CheckpointRestored,
    CheckpointTriggerMode,
    ExecutionSnapshot,
    FileStore,
    InMemoryStore,
    JSONSerializer,
    KeepCriticalOnly,
    KeepEveryNth,
    KeepLastN,
    MessagePackSerializer,
)


@pytest.mark.asyncio
async def test_snapshot_creation_and_load_in_memory():
    store = InMemoryStore()
    config = CheckpointConfig(enable_disk_storage=False, max_checkpoints=10)
    manager = CheckpointManager(config=config, store=store)

    events = []
    def observer(event: CheckpointEvent):
        events.append(event)

    manager.add_observer(observer)

    snapshot = await manager.create_snapshot(
        agent_name="ExecutorAgent",
        agent_role="Executor",
        query="Solve math puzzle",
        reasoning_so_far=["Step 1: Analyzed equation", "Step 2: Factored terms"],
        current_plan="Solve quadratic equation",
        tool_history=[{"tool": "calculator", "args": {"expr": "2+2"}, "result": "4"}],
        step_number=1,
        execution_id="exec_math_1",
    )

    assert snapshot.agent_name == "ExecutorAgent"
    assert snapshot.step_number == 1

    loaded = await manager.load(snapshot.checkpoint_id)
    assert loaded.checkpoint_id == snapshot.checkpoint_id
    assert loaded.query == snapshot.query
    assert list(loaded.reasoning_so_far) == ["Step 1: Analyzed equation", "Step 2: Factored terms"]

    # Verify event observers captured events
    created_events = [e for e in events if isinstance(e, CheckpointCreated)]
    loaded_events = [e for e in events if isinstance(e, CheckpointLoaded)]
    assert len(created_events) == 1
    assert len(loaded_events) == 1


@pytest.mark.asyncio
async def test_snapshot_immutability():
    snapshot = ExecutionSnapshot(
        checkpoint_id="chk_test",
        agent_name="Agent",
        agent_role="Role",
        timestamp=100.0,
        query="Query",
        reasoning_so_far=("Step 1",),
        current_plan=None,
        tool_history=(),
        retrieval_history=(),
        memory_state={},
        context_window=(),
        generated_response=None,
        token_usage={},
        latency=0.5,
        step_number=1,
    )

    with pytest.raises(Exception):  # Frozen dataclass reassignment error
        snapshot.agent_name = "NewName"  # type: ignore


@pytest.mark.asyncio
async def test_file_store_and_compression():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CheckpointConfig(
            storage_dir=tmp_dir,
            enable_disk_storage=True,
            compress_old=True,
            max_checkpoints=10,
        )
        store = FileStore(tmp_dir)
        manager = CheckpointManager(config=config, store=store)

        s1 = await manager.create_snapshot(
            agent_name="SkepticAgent",
            agent_role="Skeptic",
            query="Verify hypothesis",
            reasoning_so_far=["Critique 1"],
            step_number=1,
            execution_id="exec_verify",
        )

        s2 = await manager.create_snapshot(
            agent_name="SkepticAgent",
            agent_role="Skeptic",
            query="Verify hypothesis",
            reasoning_so_far=["Critique 1", "Critique 2"],
            step_number=2,
            execution_id="exec_verify",
        )

        # Older snapshot s1 should be compressed to GZIP
        metas = await manager.list("exec_verify")
        assert len(metas) == 2

        loaded_s1 = await manager.load(s1.checkpoint_id)
        assert loaded_s1.checkpoint_id == s1.checkpoint_id
        assert list(loaded_s1.reasoning_so_far) == ["Critique 1"]


@pytest.mark.asyncio
async def test_hash_validation_detects_corruption():
    store = InMemoryStore()
    manager = CheckpointManager(store=store)

    snap = await manager.create_snapshot(
        agent_name="Strategist",
        agent_role="Strategist",
        query="Plan workflow",
        reasoning_so_far=["Phase 1"],
        step_number=1,
        execution_id="exec_plan",
    )

    # Corrupt raw bytes in store
    cid = snap.checkpoint_id
    raw_bytes, meta = store._payloads[cid], store._metadata[cid]
    store._payloads[cid] = raw_bytes + b"CORRUPTED_BYTES"

    with pytest.raises(CheckpointCorrupted):
        await manager.load(cid)


@pytest.mark.asyncio
async def test_retention_policy_keep_last_n():
    store = InMemoryStore()
    config = CheckpointConfig(enable_disk_storage=False, max_checkpoints=2)
    policy = KeepLastN(n=2)
    manager = CheckpointManager(config=config, store=store, policy=policy)

    for i in range(1, 6):
        await manager.create_snapshot(
            agent_name="Triage",
            agent_role="Triage",
            query="Route query",
            reasoning_so_far=[f"Reasoning step {i}"],
            step_number=i,
            execution_id="exec_triage",
        )
        await asyncio.sleep(0.01)

    remaining = await manager.list("exec_triage")
    assert len(remaining) == 2
    # Only steps 4 and 5 should remain
    snaps = [await manager.load(store._extract_checkpoint_id(m) if hasattr(store, '_extract_checkpoint_id') else m.storage_location.rsplit("://", 1)[-1]) for m in remaining]
    step_numbers = [s.step_number for s in snaps]
    assert step_numbers == [4, 5]


@pytest.mark.asyncio
async def test_rollback_and_replay():
    store = InMemoryStore()
    config = CheckpointConfig(enable_disk_storage=False, max_checkpoints=10)
    manager = CheckpointManager(config=config, store=store)

    s1 = await manager.create_snapshot(
        agent_name="Synthesizer",
        agent_role="Synthesizer",
        query="Draft report",
        reasoning_so_far=["Intro"],
        step_number=1,
        execution_id="exec_synth",
    )

    s2 = await manager.create_snapshot(
        agent_name="Synthesizer",
        agent_role="Synthesizer",
        query="Draft report",
        reasoning_so_far=["Intro", "Body"],
        step_number=2,
        execution_id="exec_synth",
    )

    # Test Rollback
    rb_snapshot = await manager.rollback(s1.checkpoint_id)
    assert rb_snapshot.checkpoint_id == s1.checkpoint_id
    assert list(rb_snapshot.reasoning_so_far) == ["Intro"]

    # Test Replay Engine
    replay_engine = await manager.replay("exec_synth")
    assert replay_engine.total_steps == 2
    assert replay_engine.first().checkpoint_id == s1.checkpoint_id
    assert replay_engine.next().checkpoint_id == s2.checkpoint_id
    assert replay_engine.previous().checkpoint_id == s1.checkpoint_id
    assert replay_engine.last().checkpoint_id == s2.checkpoint_id


@pytest.mark.asyncio
async def test_serializers_and_trigger_modes():
    json_ser = JSONSerializer()
    msg_ser = MessagePackSerializer()

    snap = ExecutionSnapshot(
        checkpoint_id="chk_ser",
        agent_name="Agent",
        agent_role="Role",
        timestamp=123.456,
        query="Q",
        reasoning_so_far=["R1"],
        current_plan="P",
        tool_history=[{"tool": "t1"}],
        retrieval_history=[],
        memory_state={"key": "val"},
        context_window=[],
        generated_response="Resp",
        token_usage={"total": 100},
        latency=1.2,
        step_number=5,
    )

    json_bytes = json_ser.serialize(snap)
    res_json = json_ser.deserialize(json_bytes)
    assert res_json.checkpoint_id == snap.checkpoint_id

    msg_bytes = msg_ser.serialize(snap)
    res_msg = msg_ser.deserialize(msg_bytes)
    assert res_msg.checkpoint_id == snap.checkpoint_id

    # Test trigger mode check
    config = CheckpointConfig(trigger_mode=CheckpointTriggerMode.STEPS, checkpoint_interval=5)
    mgr = CheckpointManager(config=config)

    assert mgr.should_checkpoint(CheckpointTriggerMode.STEPS, 5) is True
    assert mgr.should_checkpoint(CheckpointTriggerMode.STEPS, 3) is False
