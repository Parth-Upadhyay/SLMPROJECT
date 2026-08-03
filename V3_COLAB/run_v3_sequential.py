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

from dotenv import load_dotenv
load_dotenv()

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
    prm_config = PRMConfig(provider_name="default", model_name="launch/ThinkPRM-1.5B", max_tokens=2048, cache_enabled=True, timeout=600.0)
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
        max_tokens=2048,  # Restored for full reasoning trace
        triage_model="phi4-mini:latest",
        executor_model="qwen2.5:3b",
        skeptic_model="phi4-mini:latest",
        strategist_model="deepseek-r1:1.5b",
        synthesizer_model="qwen2.5:3b"
    )
    pipeline = CouncilPipeline(config=council_config, provider=provider)

    print("\n" + "=" * 80)
    print("SEQUENTIAL EXECUTION TRACE")
    print("=" * 80)
    
    print("=" * 80 + "\n")

    queries = [
        "What is quantum entanglement and its philosophical implications?",
        "Explain the concept of entropy in thermodynamics and give an example.",
        "Solve the differential equation dy/dx = x^2 + 2x.",
    ]
    
    session_execution_id = "shared_sequential_session_001"
    
    for i, query in enumerate(queries):
        print("#" * 80)
        print(f"QUERY {i+1}/{len(queries)}: {query}")
        print("#" * 80)
        
        execution_id = session_execution_id
        
        # Emit start telemetry
        if i == 0:
            await telemetry.collect_event(AgentStarted(execution_id=execution_id, agent_name="System", query=query))

        # Create Initial Checkpoint
        ckpt_id = (await checkpoint.create_snapshot(
            execution_id=execution_id,
            agent_name="System",
            agent_role="Initializer",
            query=query,
            reasoning_so_far=[],
            metadata={"pipeline": "initialized"}
        )).checkpoint_id
        print(f"[*] Checkpoint Created: {ckpt_id}")

        # Run Council
        print(f"[*] Executing Council Pipeline...")
        answer = await pipeline.run(query)
        
        # Collect tokens from council sub-agents
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_all_tokens = 0
        total_reasoning_len = 0
        
        if answer.council_result:
            for agent_res in [answer.council_result.executor, answer.council_result.skeptic, answer.council_result.strategist]:
                if agent_res:
                    tu = agent_res.token_usage
                    total_prompt_tokens += tu.get("prompt_tokens", 0)
                    total_completion_tokens += tu.get("completion_tokens", 0)
                    total_all_tokens += tu.get("total_tokens", 0)
                    total_reasoning_len += len(agent_res.response)
                    
        total_reasoning_len += len(answer.response)
        
        collector = telemetry.get_or_create_collector(execution_id, "System", "Orchestrator")
        collector.prompt_tokens += total_prompt_tokens
        collector.completion_tokens += total_completion_tokens
        collector.reasoning_length += total_reasoning_len
        
        # Emit end telemetry
        await telemetry.collect_event(AgentFinished(execution_id=execution_id, agent_name="System", response=answer.response, latency_ms=answer.total_latency_ms))

        # Evaluate reasoning with PRM (if complex)
        prm_reward = None
        if answer.council_result and answer.council_result.executor:
            print("[*] Evaluating Executor reasoning trace with PRM...")
            prm_res = await prm_adapter.evaluate_step(
                query=query,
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
            query=query,
            reasoning_so_far=[],
            generated_response=answer.response,
            metadata={"pipeline": "completed"}
        )).checkpoint_id

        print("\n" + "-" * 40)
        print("COUNCIL OUTPUT BREAKDOWN")
        print("-" * 40)
        print(answer.format_breakdown())
        
        print("\n" + "-" * 40)
        print("COGNITIVE STATE PIPELINE")
        print("-" * 40)
        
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
        
        print("-> Cognitive Health Vector:")
        for k, v in vector.__dict__.items():
            if isinstance(v, float):
                print(f"   {k.replace('_', ' ').title()}: {v:.3f}")
        
        # Observe the Health Vector through the PCSE
        state_dist = await pcse.observe(vector)
        
        print("\n-> PCSE State Inference:")
        print(f"   Current State: {state_dist.current_state.value}")
        print(f"   Prediction Confidence:  {state_dist.transition_confidence:.3f}")
        print(f"   P(Failure in 3 steps):  {state_dist.failure_probability:.3f}")
        
        # Let the ACO decide what to do next based on the state distribution!
        decision = await aco.execute_policy(execution_id, state_dist)
        
        print("\n-> ACO Intervention Decision:")
        print(f"   Selected Action: {decision.action.value}")
        print(f"   Explanation:     {decision.explanation}")
                
    print("\n" + "=" * 80)
    print("Sequential Integration Test Completed Successfully.")

if __name__ == "__main__":
    asyncio.run(main())
