"""
Unit tests for V3 Telemetry Subsystem
======================================
"""

import asyncio
from pathlib import Path
import tempfile
import pytest

from V3.telemetry import (
    AgentFinished,
    AgentStarted,
    CSVTelemetryStore,
    CosineSimilarityCalculator,
    DefaultTFIDFEmbedder,
    InMemoryTelemetryStore,
    JSONLTelemetryStore,
    MetricCalculator,
    ParquetTelemetryStore,
    TelemetryCollector,
    TelemetryConfig,
    TelemetryEvent,
    TelemetryManager,
    TelemetryObserver,
    TelemetryPacket,
    ToolFailed,
    ToolFinished,
    ToolStarted,
)


@pytest.mark.asyncio
async def test_telemetry_packet_immutability():
    packet = TelemetryPacket(
        packet_id="pkt_1",
        execution_id="exec_1",
        checkpoint_id=None,
        agent_name="ExecutorAgent",
        agent_role="Executor",
        timestamp=100.0,
        step_number=1,
        query="Solve task",
        current_response="Answer",
        latency_ms=150.0,
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70,
        context_length=100,
        reasoning_length=30,
        tool_calls=1,
        tool_failures=0,
        retrieval_requests=0,
        retrieval_failures=0,
        memory_reads=1,
        memory_writes=0,
    )

    with pytest.raises(Exception):
        packet.agent_name = "NewAgent"  # type: ignore


@pytest.mark.asyncio
async def test_event_bus_observer():
    events = []

    def subscriber(event: TelemetryEvent):
        events.append(event)

    bus = TelemetryObserver()
    bus.subscribe(subscriber)

    e1 = AgentStarted(execution_id="exec_1", agent_name="Executor", query="Query text")
    e2 = ToolStarted(execution_id="exec_1", agent_name="Executor", tool_name="Calculator")

    await bus.notify(e1)
    await bus.notify(e2)

    assert len(events) == 2
    assert events[0].agent_name == "Executor"
    assert events[1].tool_name == "Calculator"


@pytest.mark.asyncio
async def test_metric_calculator():
    calc = MetricCalculator()

    # Tool rates
    assert calc.compute_tool_success_rate(5, 1) == 0.8
    assert calc.compute_tool_failure_rate(5, 1) == 0.2

    # Repetition metrics & loop score
    text = "This is a sentence. This is a sentence. This is a sentence."
    rep = calc.compute_repetition_metrics(text)
    assert rep["repeated_sentences"] > 0.0
    assert rep["loop_score"] > 0.0

    # Similarity metrics
    sim = calc.compute_similarity("Analysis of data", "Analysis of raw data")
    assert 0.0 <= sim <= 1.0

    # Logprob metrics
    lp = calc.compute_logprob_metrics([-0.1, -0.5, -0.2])
    assert lp["avg_logprob"] is not None
    assert lp["token_entropy"] is not None


@pytest.mark.asyncio
async def test_telemetry_manager_publish_and_history():
    store = InMemoryTelemetryStore()
    config = TelemetryConfig(max_history=5)
    manager = TelemetryManager(config=config, store=store)

    # Register custom metric
    manager.register_metric("custom_token_ratio", lambda p: p.completion_tokens / max(1, p.prompt_tokens))

    collector = manager.get_or_create_collector("exec_test", "SkepticAgent", "Skeptic")
    collector.prompt_tokens = 100
    collector.completion_tokens = 50
    collector.query = "Verify plan"
    collector.current_response = "Plan looks good."

    published = await manager.publish(collector, reasoning_steps=["Analyzed constraints", "Verified logic"])

    assert published.execution_id == "exec_test"
    assert published.metadata["features"]["custom_custom_token_ratio"] == 0.5

    # Query latest and history
    latest_pkt = await manager.latest("exec_test", "SkepticAgent")
    assert latest_pkt is not None
    assert latest_pkt.packet_id == published.packet_id

    latencies = await manager.history(agent="SkepticAgent", metric="latency_ms")
    assert len(latencies) == 1


@pytest.mark.asyncio
async def test_storage_backends_jsonl_csv_export():
    with tempfile.TemporaryDirectory() as tmp_dir:
        jsonl_path = Path(tmp_dir) / "telemetry.jsonl"
        csv_path = Path(tmp_dir) / "telemetry.csv"

        jsonl_store = JSONLTelemetryStore(jsonl_path)
        csv_store = CSVTelemetryStore(csv_path)

        pkt = TelemetryPacket(
            packet_id="pkt_export",
            execution_id="exec_exp",
            checkpoint_id=None,
            agent_name="Strategist",
            agent_role="Strategist",
            timestamp=200.0,
            step_number=1,
            query="Strategy query",
            current_response="Strategy response",
            latency_ms=80.0,
            prompt_tokens=40,
            completion_tokens=10,
            total_tokens=50,
            context_length=60,
            reasoning_length=20,
            tool_calls=0,
            tool_failures=0,
            retrieval_requests=1,
            retrieval_failures=0,
            memory_reads=0,
            memory_writes=1,
        )

        await jsonl_store.save(pkt)
        await csv_store.save(pkt)

        jsonl_query = await jsonl_store.query("exec_exp")
        assert len(jsonl_query) == 1
        assert jsonl_query[0].agent_name == "Strategist"

        csv_query = await csv_store.query("exec_exp")
        assert len(csv_query) == 1
        assert csv_query[0].agent_name == "Strategist"
