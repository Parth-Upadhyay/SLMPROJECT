import asyncio
import math
import time

from V3.telemetry import TelemetryPacket
from V3.prm_adapter import PRMResult
from V3.checkpoint import ExecutionSnapshot
from V3.health_monitor import (
    CognitiveHealthMonitor,
    HealthConfig,
    HealthVector,
    TrendDirection,
    ValidationError,
)

def base_config():
    return HealthConfig(
        history_size=10,
        trend_window=3,
        normalization_method="hybrid"
    )

def mock_telemetry():
    return TelemetryPacket(
        packet_id="pkt_1",
        execution_id="exec_1",
        checkpoint_id="chk_1",
        agent_name="agent_a",
        agent_role="worker",
        timestamp=time.time(),
        step_number=1,
        query="test query",
        current_response="test response",
        latency_ms=100.0,
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        context_length=100,
        reasoning_length=50,
        tool_calls=2,
        tool_failures=0,
        retrieval_requests=1,
        retrieval_failures=0,
        memory_reads=1,
        memory_writes=1,
        metadata={"features": {"loop_score": 0.1, "repeated_tokens": 0.05, "avg_logprob": -0.5}}
    )

def mock_prm():
    return PRMResult(
        sample_id="sample_1",
        timestamp=time.time(),
        provider="mock",
        model="mock-model",
        overall_reward=0.8,
        step_reward=None,
        confidence=0.9,
        reasoning_consistency=0.85,
        logical_progress=None,
        completeness=0.9,
        factual_support=None,
        uncertainty=0.1,
        evaluation_text="good",
        latency_ms=50.0,
        metadata={}
    )

def mock_snapshot():
    return ExecutionSnapshot(
        checkpoint_id="chk_1",
        agent_name="agent_a",
        agent_role="worker",
        timestamp=time.time(),
        step_number=1,
        query="test",
        reasoning_so_far=[],
        current_plan=None,
        tool_history=None,
        retrieval_history=None,
        memory_state=None,
        context_window=None,
        generated_response="res",
        token_usage=None,
        latency=0.1,
        metadata={}
    )

async def test_extraction_and_fusion():
    chm = CognitiveHealthMonitor(config=base_config())
    vector = await chm.observe(
        execution_id="exec_1",
        agent_name="agent_a",
        agent_role="worker",
        telemetry=mock_telemetry(),
        prm=mock_prm(),
        snapshot=mock_snapshot()
    )
    
    assert isinstance(vector, HealthVector)
    assert vector.execution_id == "exec_1"
    assert vector.agent_name == "agent_a"
    assert vector.reasoning_quality == 0.8
    assert vector.logical_consistency == 0.85
    assert vector.completeness == 0.9
    assert vector.uncertainty == 0.1
    assert vector.tool_reliability == 1.0
    assert vector.retrieval_reliability == 1.0
    assert vector.context_utilization == 0.5
    assert vector.loop_score == 0.1
    assert vector.latency == 0.5
    assert vector.token_usage == 0.5
    print("test_extraction_and_fusion: PASSED")

async def test_history_bounds_normalization():
    chm = CognitiveHealthMonitor(config=base_config())
    
    t1 = mock_telemetry()
    t1 = TelemetryPacket(**{**t1.__dict__, "latency_ms": 100.0})
    vec1 = await chm.observe(execution_id="exec_1", agent_name="agent_a", agent_role="worker", telemetry=t1)
    assert vec1.latency == 0.5
    
    t2 = TelemetryPacket(**{**t1.__dict__, "latency_ms": 200.0})
    vec2 = await chm.observe(execution_id="exec_1", agent_name="agent_a", agent_role="worker", telemetry=t2)
    assert vec2.latency == 0.0
    
    t3 = TelemetryPacket(**{**t1.__dict__, "latency_ms": 50.0})
    vec3 = await chm.observe(execution_id="exec_1", agent_name="agent_a", agent_role="worker", telemetry=t3)
    assert vec3.latency == 1.0
    
    t4 = TelemetryPacket(**{**t1.__dict__, "latency_ms": 125.0})
    vec4 = await chm.observe(execution_id="exec_1", agent_name="agent_a", agent_role="worker", telemetry=t4)
    assert vec4.latency == 0.5
    print("test_history_bounds_normalization: PASSED")

async def test_trend_analysis():
    chm = CognitiveHealthMonitor(config=base_config())
    t = mock_telemetry()
    
    for score in [0.1, 0.2, 0.3, 0.4]:
        meta = {"features": {"loop_score": score}}
        t_mod = TelemetryPacket(**{**t.__dict__, "metadata": meta})
        await chm.observe("exec_1", "agent_a", "worker", telemetry=t_mod)
    assert await chm.trend("exec_1", "agent_a", "loop_score") == TrendDirection.INCREASING
    
    for score in [0.4, 0.41, 0.4]:
        meta = {"features": {"loop_score": score}}
        t_mod = TelemetryPacket(**{**t.__dict__, "metadata": meta})
        await chm.observe("exec_1", "agent_a", "worker", telemetry=t_mod)
    assert await chm.trend("exec_1", "agent_a", "loop_score") == TrendDirection.STABLE
    
    for score in [0.4, 0.2, 0.0]:
        meta = {"features": {"loop_score": score}}
        t_mod = TelemetryPacket(**{**t.__dict__, "metadata": meta})
        await chm.observe("exec_1", "agent_a", "worker", telemetry=t_mod)
    assert await chm.trend("exec_1", "agent_a", "loop_score") == TrendDirection.DECREASING
    print("test_trend_analysis: PASSED")

async def test_observer_pattern_concurrency():
    chm = CognitiveHealthMonitor(config=base_config())
    t = mock_telemetry()
    received_vectors = []
    
    async def subscriber(vector: HealthVector):
        await asyncio.sleep(0.01)
        received_vectors.append(vector)
        
    await chm.subscribe(subscriber)
    
    tasks = []
    for i in range(10):
        t_mod = TelemetryPacket(**{**t.__dict__, "packet_id": f"pkt_{i}"})
        tasks.append(chm.observe("exec_1", "agent_a", "worker", telemetry=t_mod))
        
    await asyncio.gather(*tasks)
    await asyncio.sleep(0.1)
    
    assert len(received_vectors) == 10
    history = await chm.history("exec_1", "agent_a")
    assert len(history) == 10
    print("test_observer_pattern_concurrency: PASSED")

async def main():
    await test_extraction_and_fusion()
    await test_history_bounds_normalization()
    await test_trend_analysis()
    await test_observer_pattern_concurrency()
    print("All tests passed!")

if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    asyncio.run(main())
