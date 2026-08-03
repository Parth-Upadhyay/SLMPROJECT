"""
V3 Full System Integration Test
================================

This script ties together all V3 components:
1. Council Pipeline (with Ollama or Mock provider)
2. Checkpoint Manager (for state rollback/replay)
3. Telemetry Subsystem (for passive observability)
4. PRM Adapter (for process reward modeling)

Usage:
    python V3/run_v3_full_integration.py --query "What is the square root of 144, and why?"
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import argparse
import asyncio
import os
from typing import Optional

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V3_COLAB.council import (
    CouncilConfig,
    CouncilPipeline,
    MockLLMProvider,
    OllamaProvider,
)
from V3_COLAB.checkpoint import (
    CheckpointManager,
    InMemoryStore,
    JSONSerializer,
    CheckpointTriggerMode,
)
from V3_COLAB.telemetry import (
    TelemetryManager,
    InMemoryTelemetryStore,
    TelemetryConfig,
    AgentStarted,
    AgentFinished,
)
from V3_COLAB.prm_adapter import (
    PRMAdapter,
    PRMConfig,
    PRMRegistry,
    OllamaPRMProvider,
    HuggingFacePRMProvider,
)
from V3_COLAB.health_monitor import CognitiveHealthMonitor
from V3_COLAB.state_estimator import DTMCStateEstimator
from V3_COLAB.controller import AdaptiveCognitiveOrchestrator, InterventionDecision

async def main():
    parser = argparse.ArgumentParser(description="V3 Full Integration Test")
    parser.add_argument("--query", type=str, default="Explain the concept of entropy in thermodynamics and give an example.", help="Query to run")
    parser.add_argument("--provider", choices=["ollama", "mock"], default="ollama", help="LLM Provider backend (default: ollama for full local inference)")
    args = parser.parse_args()

    print("=" * 80)
    print("V3 SYSTEM INITIALIZATION")
    print("=" * 80)

    # 1. Initialize Telemetry
    print("[1/4] Initializing Telemetry Subsystem...")
    telemetry_config = TelemetryConfig()
    telemetry_storage = InMemoryTelemetryStore()
    telemetry = TelemetryManager(config=telemetry_config, store=telemetry_storage)
    
    # 2. Initialize Checkpoint Manager
    print("[2/4] Initializing Checkpoint Manager...")
    ckpt_store = InMemoryStore()
    ckpt_serializer = JSONSerializer()
    from V3_COLAB.checkpoint import CheckpointConfig
    ckpt_config = CheckpointConfig(trigger_mode=CheckpointTriggerMode.MANUAL)
    checkpoint = CheckpointManager(
        config=ckpt_config,
        store=ckpt_store,
        serializer=ckpt_serializer
    )

    # 3. Initialize PRM Adapter
    print("[3/4] Initializing PRM Adapter...")
    prm_registry = PRMRegistry()
    await prm_registry.register_provider("default", HuggingFacePRMProvider(model_id="launch/ThinkPRM-1.5B"), set_default=True)
    prm_config = PRMConfig(provider_name="default", model_name="launch/ThinkPRM-1.5B", cache_enabled=True)
    prm_adapter = PRMAdapter(config=prm_config, registry=prm_registry)

    # 4. Initialize Cognitive Health Monitor, PCSE & ACO
    print("[4/5] Initializing Cognitive Health Monitor, State Estimator, & ACO...")
    chm = CognitiveHealthMonitor()
    pcse = DTMCStateEstimator()
    aco = AdaptiveCognitiveOrchestrator()
    
    # Subscribe to ACO decisions to demonstrate event-driven architecture
    async def on_decision(exec_id: str, decision: InterventionDecision):
        print(f"\n[EVENT BUS] Received Intervention Decision for '{exec_id}': {decision.action.value} (Confidence: {decision.confidence:.2f})")
    
    await aco.events.subscribe(on_decision)

    # 5. Initialize Council Swarm
    print("[5/5] Initializing Council Swarm...")
    if args.provider == "ollama":
        try:
            provider = OllamaProvider(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
            # Test connection briefly
            await provider.generate("phi4-mini:latest", "system", "hi", max_tokens=1)
            print("      Ollama connection established.")
        except Exception as e:
            print(f"      [WARNING] Could not connect to Ollama ({e}). Falling back to Mock.")
            provider = MockLLMProvider()
    else:
        provider = MockLLMProvider()

    council_config = CouncilConfig(
        triage_model="phi4-mini:latest",
        executor_model="qwen2.5:3b",
        skeptic_model="phi4-mini:latest",
        strategist_model="deepseek-r1:1.5b",
        synthesizer_model="qwen2.5:3b"
    )
    pipeline = CouncilPipeline(config=council_config, provider=provider)

    print("\n" + "=" * 80)
    print("EXECUTION TRACE")
    print("=" * 80)
    
    execution_id = "exec_full_run_01"
    
    # Emit start telemetry
    await telemetry.collect_event(AgentStarted(execution_id=execution_id, agent_name="System", query=args.query))

    # Create Initial Checkpoint
    ckpt_id = (await checkpoint.create_snapshot(
        execution_id=execution_id,
        agent_name="System",
        agent_role="Initializer",
        query=args.query,
        reasoning_so_far=[],
        metadata={"pipeline": "initialized"}
    )).checkpoint_id
    print(f"[*] Checkpoint Created: {ckpt_id}")

    # Run Council
    print(f"[*] Executing Council Pipeline with query: '{args.query}'")
    answer = await pipeline.run(args.query)
    
    # Emit end telemetry
    await telemetry.collect_event(AgentFinished(execution_id=execution_id, agent_name="System", response=answer.response, latency_ms=answer.total_latency_ms))

    # Evaluate reasoning with PRM (if complex)
    prm_reward = None
    if answer.council_result and answer.council_result.executor:
        print("[*] Evaluating Executor reasoning trace with PRM...")
        prm_res = await prm_adapter.evaluate_step(
            query=args.query,
            current_step=answer.council_result.executor.response,
            previous_steps=[],
            execution_id=execution_id,
            agent_name=answer.council_result.executor.agent_name,
            agent_role=answer.council_result.executor.role
        )
        prm_reward = prm_res.overall_reward
        print(f"[*] PRM Evaluation Complete. Reward Score: {prm_reward}")

    # Build and publish telemetry packet for the System agent
    collector = telemetry.get_or_create_collector(execution_id, "System", "Orchestrator")
    if prm_reward is not None:
        collector.metadata["prm_reward"] = prm_reward
    await telemetry.publish(collector)

    # Create Final Checkpoint
    final_ckpt = (await checkpoint.create_snapshot(
        execution_id=execution_id,
        agent_name="System",
        agent_role="Finalizer",
        query=args.query,
        reasoning_so_far=[],
        generated_response=answer.response,
        metadata={"pipeline": "completed"}
    )).checkpoint_id
    print(f"[*] Final Checkpoint Created: {final_ckpt}")

    print("\n" + "=" * 80)
    print("COUNCIL OUTPUT BREAKDOWN")
    print("=" * 80)
    print(answer.format_breakdown())
    
    print("\n" + "=" * 80)
    print("SYSTEM HEALTH REPORT (Telemetry)")
    print("=" * 80)
    history = await telemetry.history(execution=execution_id)
    for pkt in history:
        print(f"[{pkt.timestamp}] Agent '{pkt.agent_name}' ({pkt.agent_role}) | Latency: {pkt.latency_ms:.2f}ms | Meta: {pkt.metadata}")
        
    print("\n" + "=" * 80)
    print("COGNITIVE HEALTH VECTOR (CHM)")
    print("=" * 80)
    
    # Observe all streams through CHM
    latest_telemetry = await telemetry.latest(execution_id, "System")
    latest_snapshot = await checkpoint.latest(execution_id)
    
    vector = await chm.observe(
        execution_id=execution_id,
        agent_name="System",
        agent_role="Finalizer",
        telemetry=latest_telemetry,
        prm=prm_res if prm_reward is not None else None,
        snapshot=latest_snapshot
    )
    
    for k, v in vector.__dict__.items():
        if isinstance(v, float):
            print(f"  - {k.replace('_', ' ').title()}: {v:.3f}")
        elif v is not None and not isinstance(v, dict):
            print(f"  - {k.replace('_', ' ').title()}: {v}")
            
    print("\n" + "=" * 80)
    print("PROBABILISTIC COGNITIVE STATE (PCSE)")
    print("=" * 80)
    
    # Observe the Health Vector through the PCSE
    state_dist = await pcse.observe(vector)
    
    print(f"  - Inferred Current State: {state_dist.current_state.value}")
    print(f"  - Prediction Confidence:  {state_dist.transition_confidence:.3f}")
    print(f"  - P(Failure in 3 steps):  {state_dist.failure_probability:.3f}")
    print("\n  State Probability Distribution (K=1):")
    for st, prob in state_dist.state_probabilities.items():
        print(f"    * {st.value}: {prob:.3f}")
        
    print("\n" + "=" * 80)
    print("ADAPTIVE COGNITIVE ORCHESTRATOR (ACO)")
    print("=" * 80)
    
    # Let the ACO decide what to do next based on the state distribution!
    decision = await aco.execute_policy(execution_id, state_dist)
    
    print(f"  - Selected Action: {decision.action.value}")
    print(f"  - Priority (ROI):  {decision.priority:.2f}")
    print(f"  - Cost Estimate:   {decision.estimated_cost:.3f}")
    print(f"  - Explanation:     {decision.explanation}")
            
    print(f"\nAll {len(await checkpoint.list(execution_id))} checkpoints securely saved.")
    print("V3 Integration Test Completed Successfully.")

if __name__ == "__main__":
    asyncio.run(main())
