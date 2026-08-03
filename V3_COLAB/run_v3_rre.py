import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V3_COLAB.runtime_engine import (
    RuntimeConfig,
    RuntimeEngine,
    PipelineExecutor,
    ExecutionContext,
    ModuleRegistry,
    JSONSerializer,
)

from V3_COLAB.telemetry import (
    TelemetryManager,
    InMemoryTelemetryStore,
    TelemetryConfig,
    AgentStarted,
    AgentFinished,
)
from V3_COLAB.checkpoint import (
    CheckpointManager,
    InMemoryStore,
    JSONSerializer as CheckpointJSONSerializer,
    CheckpointTriggerMode,
    CheckpointConfig,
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
from V3_COLAB.council import (
    CouncilConfig,
    CouncilPipeline,
    MockLLMProvider,
    OllamaProvider,
)


class V3SequentialPipeline(PipelineExecutor):
    """
    Implements the core execution loop for the V3 Sequential Architecture
    using the Research Runtime Engine interfaces.
    """
    async def execute(self, query: str, context: ExecutionContext, modules: ModuleRegistry) -> str:
        # Retrieve modules from registry
        pipeline: CouncilPipeline = modules.get("council_pipeline")
        telemetry: TelemetryManager = modules.get("telemetry_manager")
        checkpoint: CheckpointManager = modules.get("checkpoint_manager")
        prm_adapter: PRMAdapter = modules.get("prm_adapter")

        execution_id = context.session_id # Shared session ID for sequential linking
        
        # 1. Trigger Checkpoint
        snapshot = await checkpoint.create_snapshot(
            execution_id=execution_id,
            agent_name="System",
            agent_role="Orchestrator",
            query=query,
            reasoning_so_far=[],
            metadata={"source": "v3_sequential_pipeline", "session_id": context.session_id}
        )
        print(f"[*] Checkpoint Created: {snapshot.checkpoint_id}")

        # 2. Run Council
        print(f"[*] Executing Council Pipeline...")
        await telemetry.collect_event(AgentStarted(execution_id=execution_id, agent_name="System", query=query))
        answer = await pipeline.run(query)

        # 3. Evaluate reasoning trace with PRM if COMPLEX
        prm_reward = None
        prm_res = None
        if answer.council_result and answer.council_result.executor:
            print(f"[*] Evaluating Executor reasoning trace with PRM...")
            try:
                prm_res = await prm_adapter.evaluate_step(
                    query=query,
                    current_step=answer.council_result.executor.response,
                    previous_steps=[],
                    execution_id=execution_id,
                    agent_name="System",
                    agent_role="Executor"
                )
                prm_reward = prm_res.overall_reward
                print(f"[*] PRM Evaluation Complete. Reward Score: {prm_reward}")
                print("\n--- PRM REASONING TRACE ---")
                print(prm_res.evaluation_text.strip())
                print("---------------------------\n")
            except Exception as e:
                print(f"[*] PRM Evaluation Failed: {e}")

        # 4. Telemetry aggregation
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
        
        await telemetry.collect_event(AgentFinished(execution_id=execution_id, agent_name="System", response=answer.response, latency_ms=answer.total_latency_ms))
        
        # Stash intermediate data in context metadata for hooks to use
        context.metadata["prm_reward"] = prm_reward
        context.metadata["prm_res"] = prm_res
        context.metadata["answer"] = answer
        
        return answer.format_breakdown()


async def post_execution_hook(context: ExecutionContext, result: any):
    """
    Hook triggered on ExecutionFinish.
    Runs the Cognitive Health Monitor, PCSE, and ACO.
    """
    # Note: the 'result' argument is the ExecutionResult object
    modules: ModuleRegistry = context.metadata.get("_modules") # injected during setup
    if not modules:
        return
        
    telemetry: TelemetryManager = modules.get("telemetry_manager")
    checkpoint: CheckpointManager = modules.get("checkpoint_manager")
    chm: CognitiveHealthMonitor = modules.get("cognitive_health_monitor")
    pcse: DTMCStateEstimator = modules.get("dtmc_state_estimator")
    aco: AdaptiveCognitiveOrchestrator = modules.get("adaptive_cognitive_orchestrator")
    verifier = modules.get("runtime_verifier")
    
    execution_id = context.session_id
    prm_reward = context.metadata.get("prm_reward")
    prm_res = context.metadata.get("prm_res")
    
    # Update collector metadata
    collector = telemetry.get_or_create_collector(execution_id, "System", "Orchestrator")
    if prm_reward is not None:
        collector.metadata["prm_reward"] = prm_reward
    await telemetry.publish(collector)
    
    latest_telemetry = await telemetry.latest(execution_id, "System")
    latest_snapshot = await checkpoint.latest(execution_id)
    
    # 5. Cognitive Health Monitor Observation
    print("\n----------------------------------------")
    print("COGNITIVE STATE PIPELINE")
    print("----------------------------------------")
    vector = await chm.observe(
        execution_id=execution_id,
        agent_name="System",
        agent_role="Finalizer",
        telemetry=latest_telemetry,
        prm=prm_res if prm_reward is not None else None,
        snapshot=latest_snapshot
    )
    
    print("-> Cognitive Health Vector:")
    print(f"   Timestamp: {vector.timestamp:.3f}")
    print(f"   Reasoning Quality: {vector.reasoning_quality:.3f}" if vector.reasoning_quality is not None else "   Reasoning Quality: N/A")
    print(f"   Reasoning Progress: {vector.reasoning_progress:.3f}" if vector.reasoning_progress is not None else "   Reasoning Progress: N/A")
    print(f"   Latency: {vector.latency:.3f}" if vector.latency is not None else "   Latency: N/A")
    print(f"   Token Usage: {vector.token_usage:.3f}" if vector.token_usage is not None else "   Token Usage: N/A")
    print(f"   Reasoning Length: {vector.reasoning_length:.3f}" if vector.reasoning_length is not None else "   Reasoning Length: N/A")
    print(f"   Loop Score: {vector.loop_score:.3f}" if vector.loop_score is not None else "   Loop Score: N/A")
    print(f"   Repetition Score: {vector.repetition_score:.3f}" if vector.repetition_score is not None else "   Repetition Score: N/A")
    print(f"   Similarity Drift: {vector.similarity_drift:.3f}\n" if vector.similarity_drift is not None else "   Similarity Drift: N/A\n")

    # 6. PCSE State Inference
    inferred_state = await pcse.observe(vector)
    print("-> PCSE State Inference:")
    print(f"   Current State: {inferred_state.current_state.value}" if inferred_state and inferred_state.current_state else "   Current State: N/A")
    print(f"   Prediction Confidence:  {inferred_state.transition_confidence:.3f}" if inferred_state and getattr(inferred_state, 'transition_confidence', None) is not None else "   Prediction Confidence:  N/A")
    print(f"   P(Failure in 3 steps):  {inferred_state.failure_probability:.3f}\n" if inferred_state and getattr(inferred_state, 'failure_probability', None) is not None else "   P(Failure in 3 steps):  N/A\n")

    # 7. ACO Intervention Decision
    decision = await aco.decide(execution_id, inferred_state)
    print("-> ACO Intervention Decision:")
    print(f"   Selected Action: {decision.action.value}" if decision and decision.action else "   Selected Action: N/A")
    print(f"   Explanation:     {decision.explanation}" if decision and decision.explanation else "   Explanation:     N/A")
    
    # 8. Runtime Cognitive Verification
    print("\n----------------------------------------")
    print("RUNTIME COGNITIVE VERIFICATION")
    print("----------------------------------------")
    if verifier:
        await verifier.verify(
            execution_id=execution_id,
            agent_name="System",
            checkpoint_id=latest_snapshot.checkpoint_id if latest_snapshot else None,
            telemetry=latest_telemetry,
            prm=prm_res if prm_reward is not None else None,
            snapshot=latest_snapshot,
            health_vector=vector,
            inferred_state=inferred_state,
            decision=decision,
            reasoning_progress=vector.reasoning_progress if vector else None,
            loop_score=vector.loop_score if vector else None,
            token_usage=vector.token_usage if vector else None,
            reasoning_length=vector.reasoning_length if vector else None
        )
    
    print("================================================================================")
    

async def main():
    parser = argparse.ArgumentParser(description="V3 RRE Integration Test")
    parser.add_argument("--provider", choices=["ollama", "mock"], default="ollama", help="LLM Provider backend")
    args = parser.parse_args()

    print("=" * 80)
    print("RRE V3 SYSTEM INITIALIZATION")
    print("=" * 80)

    # 1. Initialize Runtime Engine
    config = RuntimeConfig(pipeline="v3_sequential", timeout=1200.0)
    engine = RuntimeEngine(config)
    await engine.initialize()

    # 2. Instantiate and Register Modules
    print("[1/6] Initializing Telemetry Subsystem...")
    telemetry = TelemetryManager(config=TelemetryConfig(), store=InMemoryTelemetryStore())
    await engine.register_module("telemetry_manager", telemetry)
    
    print("[2/6] Initializing Checkpoint Manager...")
    checkpoint = CheckpointManager(
        config=CheckpointConfig(trigger_mode=CheckpointTriggerMode.MANUAL),
        store=InMemoryStore(),
        serializer=CheckpointJSONSerializer()
    )
    await engine.register_module("checkpoint_manager", checkpoint)

    print("[3/6] Initializing PRM Adapter...")
    prm_registry = PRMRegistry()
    await prm_registry.register_provider("default", HuggingFacePRMProvider(model_id="Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"), set_default=True)
    prm_config = PRMConfig(provider_name="default", model_name="Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B", max_tokens=2048, cache_enabled=True, timeout=600.0)
    prm_adapter = PRMAdapter(config=prm_config, registry=prm_registry)
    await engine.register_module("prm_adapter", prm_adapter)

    print("[4/6] Initializing Cognitive State Pipeline...")
    chm = CognitiveHealthMonitor()
    pcse = DTMCStateEstimator()
    aco = AdaptiveCognitiveOrchestrator()
    await engine.register_module("cognitive_health_monitor", chm)
    await engine.register_module("dtmc_state_estimator", pcse)
    await engine.register_module("adaptive_cognitive_orchestrator", aco)
    
    print("[5/6] Initializing Runtime Cognitive Verifier...")
    from verifier import RuntimeVerifier, VerificationConfig, VerificationObserver, VerificationResult, Violation
    verifier_config = VerificationConfig()
    verifier = RuntimeVerifier(verifier_config)
    
    class ConsoleVerifierObserver(VerificationObserver):
        async def on_verification_started(self, execution_id: str): pass
        async def on_verification_finished(self, result: VerificationResult):
            print(f"-> Verification Result: {'PASSED' if result.verified else 'FAILED'} (Confidence: {result.confidence:.2f})")
        async def on_violation_detected(self, violation: Violation):
            print(f"   [!] VIOLATION ({violation.severity.name}): {violation.invariant_name} - {violation.description}")
        async def on_critical_violation(self, violation: Violation): pass

    verifier.subscribe(ConsoleVerifierObserver())
    await engine.register_module("runtime_verifier", verifier)
    
    # Event Bus Subscription for ACO
    async def on_decision(exec_id: str, decision: InterventionDecision):
        print(f"[EVENT BUS] Received Intervention Decision for '{exec_id}': {decision.action.value} (Confidence: {decision.confidence:.2f})")
    await aco.events.subscribe(on_decision)

    print("[6/6] Initializing Council Swarm...")
    if args.provider == "ollama":
        try:
            provider = OllamaProvider(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
            await provider.generate("phi4-mini:latest", "system", "hi", max_tokens=1)
            print("      Ollama connection established.")
        except Exception as e:
            print(f"      [WARNING] Could not connect to Ollama ({e}). Falling back to Mock.")
            provider = MockLLMProvider()
    else:
        provider = MockLLMProvider()

    council_config = CouncilConfig(
        max_tokens=2048,
        triage_model="phi4-mini:latest",
        executor_model="qwen2.5:3b",
        skeptic_model="phi4-mini:latest",
        strategist_model="deepseek-r1:1.5b",
        synthesizer_model="qwen2.5:3b"
    )
    pipeline = CouncilPipeline(config=council_config, provider=provider)
    await engine.register_module("council_pipeline", pipeline)

    # 3. Register Pipeline Executor
    await engine.register_pipeline("v3_sequential", V3SequentialPipeline())
    
    # 4. Register Hooks
    # We need a way for the hook to access modules. We can inject it into a closure or context metadata
    async def hook_wrapper(context: ExecutionContext, result: any):
        context.metadata["_modules"] = engine.modules
        await post_execution_hook(context, result)
        
    engine.hooks.register("ExecutionFinish", hook_wrapper)

    print("\n" + "=" * 80)
    print("SEQUENTIAL EXECUTION TRACE (RRE MANAGED)")
    print("=" * 80)

    queries = [
        "What is quantum entanglement and its philosophical implications?",
        "Explain the concept of entropy in thermodynamics and give an example.",
        "Solve the differential equation dy/dx = x^2 + 2x."
    ]

    session_execution_id = "shared_sequential_session_rre_001"

    for i, query in enumerate(queries, 1):
        print(f"\n################################################################################")
        print(f"QUERY {i}/{len(queries)}: {query}")
        print(f"################################################################################")
        
        # Engine execution triggers all registered modules and hooks
        result = await engine.run(query, experiment_id="rre_demo", session_id=session_execution_id)
        
        print("\n----------------------------------------")
        print("COUNCIL OUTPUT BREAKDOWN")
        print("----------------------------------------")
        print(result.final_answer)
        
    await engine.shutdown()
    print("\n================================================================================")
    print("RRE Sequential Integration Test Completed Successfully.")

if __name__ == "__main__":
    asyncio.run(main())
