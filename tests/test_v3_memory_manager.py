import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from V3.memory_manager import (
    CognitiveMemoryManager,
    MemoryConfig,
    MemoryType,
    MemoryValidationError,
    MemoryConflictError,
    InMemoryStore,
    JSONMemoryStore,
    SQLiteMemoryStore
)

async def run_store_test(store_class, **kwargs):
    cmm = CognitiveMemoryManager(store=store_class(**kwargs))
    exec_id = "exec_1"
    
    # 1. Store working memory
    await cmm.remember(exec_id, MemoryType.WORKING, "solve_math", key="current_task")
    await cmm.remember(exec_id, MemoryType.WORKING, {"x": 10})
    
    # 2. Store execution memory
    await cmm.remember(exec_id, MemoryType.EXECUTION, {"tool": "calculator", "result": 10})
    
    # 3. Snapshot
    snap1 = await cmm.snapshot(exec_id, author_agent="agent_1", metadata={"tags": ["initial"]})
    assert snap1.working_memory.current_task == "solve_math"
    assert snap1.working_memory.context["x"] == 10
    assert len(snap1.execution_memory.actions) == 1
    
    # 4. Modify and snapshot again
    await asyncio.sleep(0.05)
    await cmm.remember(exec_id, MemoryType.WORKING, {"y": 20})
    snap2 = await cmm.snapshot(exec_id, author_agent="agent_2")
    
    # 5. Load and history
    history = await cmm.history(exec_id)
    assert len(history) == 2
    assert history[0].snapshot_id == snap1.snapshot_id
    assert history[1].snapshot_id == snap2.snapshot_id
    
    # 6. Verify version chain
    assert snap2.version.parent_version == snap1.version.version_id


async def test_in_memory_store():
    await run_store_test(InMemoryStore)


async def test_json_store():
    with TemporaryDirectory() as tmp:
        await run_store_test(JSONMemoryStore, base_dir=tmp)


async def test_sqlite_store():
    with TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "test.db")
        await run_store_test(SQLiteMemoryStore, db_path=db_path)


async def test_memory_validation():
    cmm = CognitiveMemoryManager(store=InMemoryStore())
    await cmm.remember("exec_bad", MemoryType.WORKING, {"x": 1})
    snap = await cmm.snapshot("exec_bad", "agent")
    
    # Manually tamper with the snapshot to cause a validation error
    import dataclasses
    bad_snap = dataclasses.replace(snap, checksum="invalid_hash_123")
    
    from V3.memory_manager import MemoryValidator
    import traceback
    try:
        MemoryValidator.validate_snapshot(bad_snap)
        assert False, "MemoryValidationError not raised"
    except MemoryValidationError:
        pass


async def test_deterministic_summarization():
    config = MemoryConfig(max_execution_memory_items=10, summary_enabled=True)
    cmm = CognitiveMemoryManager(config=config, store=InMemoryStore())
    
    exec_id = "exec_summary"
    for i in range(20):
        await cmm.remember(exec_id, MemoryType.EXECUTION, {"step": i})
        
    snap = await cmm.snapshot(exec_id, "agent")
    
    # The summarizer should have kept 5 head, 1 truncation marker, 5 tail = 11 items
    assert len(snap.execution_memory.actions) == 11
    assert snap.execution_memory.actions[5]["_truncated_"] is True
    assert snap.execution_memory.actions[5]["count"] == 10
    
    # First item should be step 0, last item should be step 19
    assert snap.execution_memory.actions[0]["step"] == 0
    assert snap.execution_memory.actions[-1]["step"] == 19


async def test_merge_conflict():
    cmm = CognitiveMemoryManager(store=InMemoryStore())
    exec_id = "exec_merge"
    
    # Base
    await cmm.remember(exec_id, MemoryType.WORKING, {"counter": 1})
    base_snap = await cmm.snapshot(exec_id, "agent")
    
    # Branch A
    await cmm.synchronize(base_snap)
    await cmm.remember(exec_id, MemoryType.WORKING, {"counter": 2})
    snap_a = await cmm.snapshot(exec_id, "agent_a")
    
    # Branch B
    await cmm.synchronize(base_snap)
    await cmm.remember(exec_id, MemoryType.WORKING, {"counter": 3})
    snap_b = await cmm.snapshot(exec_id, "agent_b")
    
    # Merge should fail due to conflict on 'counter'
    try:
        await cmm.merge(exec_id, snap_a, snap_b)
        assert False, "MemoryConflictError not raised"
    except MemoryConflictError:
        pass


async def test_pruning_protects_important():
    config = MemoryConfig(keep_last_n=1, keep_important=True)
    cmm = CognitiveMemoryManager(config=config, store=InMemoryStore())
    
    exec_id = "exec_prune"
    
    # Create an important snapshot
    await cmm.remember(exec_id, MemoryType.WORKING, {"state": "important"})
    snap_important = await cmm.snapshot(exec_id, "agent", metadata={"tags": ["milestone"]})
    
    # Create a non-important snapshot
    await cmm.remember(exec_id, MemoryType.WORKING, {"state": "junk1"})
    snap_junk1 = await cmm.snapshot(exec_id, "agent")
    
    # Create another non-important snapshot (pushes the others out of keep_last_n)
    await cmm.remember(exec_id, MemoryType.WORKING, {"state": "junk2"})
    snap_junk2 = await cmm.snapshot(exec_id, "agent")
    
    # After saving snap_junk2, pruning runs.
    # keep_last_n=1 means only snap_junk2 is strictly kept by chronological policy.
    # But keep_important=True means snap_important is protected!
    # snap_junk1 should be deleted.
    
    history = await cmm.history(exec_id)
    ids = [s.snapshot_id for s in history]
    
    assert snap_important.snapshot_id in ids
    assert snap_junk2.snapshot_id in ids
    assert snap_junk1.snapshot_id not in ids


async def main():
    await test_in_memory_store()
    await test_json_store()
    await test_sqlite_store()
    await test_memory_validation()
    await test_deterministic_summarization()
    await test_merge_conflict()
    await test_pruning_protects_important()
    print("All CMM tests passed!")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    # Handle event loop properly on windows
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
