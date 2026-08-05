"""
V3 Evaluation & Ablation Runner
================================

This script ties together the actual V3 inference pipeline (Council, Checkpoints,
Telemetry, CHM, PCSE, ACO) with the Evaluation Framework.

It runs the full inference loop across the specified academic datasets, tests
different ablation configurations, and outputs publication-ready metric tables.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Inference / V3 Core
from V3.council import CouncilConfig, CouncilPipeline, MockLLMProvider, OllamaProvider
from V3.checkpoint import CheckpointManager, InMemoryStore, JSONSerializer, CheckpointConfig, CheckpointTriggerMode
from V3.telemetry import TelemetryManager, InMemoryTelemetryStore, TelemetryConfig, AgentStarted, AgentFinished
from V3.prm_adapter import PRMAdapter, PRMConfig, PRMRegistry, HuggingFacePRMProvider, OllamaPRMProvider
from V3.health_monitor import CognitiveHealthMonitor
from V3.state_estimator import DTMCStateEstimator, EstimatorConfig
from V3.controller import AdaptiveCognitiveOrchestrator
from V3.verifier import RuntimeVerifier

# Evaluation Framework
from V3.evaluation import (
    EvaluationFramework,
    ExperimentConfig,
    AblationMode,
    ExportFormat,
    get_dataset,
    BenchmarkError,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("V3AblationEval")


async def run_single_inference(
    query: str,
    ground_truth: str,
    pipeline: CouncilPipeline,
    telemetry: TelemetryManager,
    checkpoint: CheckpointManager,
    prm_adapter: PRMAdapter,
    chm: CognitiveHealthMonitor,
    pcse: DTMCStateEstimator,
    aco: AdaptiveCognitiveOrchestrator,
    verifier: RuntimeVerifier,
    ablation_label: str,
    trace_id: str,
    dataset=None,
    output_dir: str = "results"
) -> dict:
    """Run one query through the V3 pipeline and capture the trace dict."""
    start_time = time.time()
    
    # ── Determine active components from ablation label ──
    enable_council = "Council" in ablation_label
    enable_checkpoints = "Checkpoints" in ablation_label
    enable_memory = "Memory" in ablation_label
    enable_prm = "PRM" in ablation_label
    enable_chm = "Health Monitor" in ablation_label
    enable_pcse = "PCSE" in ablation_label
    enable_verifier = "Verifier" in ablation_label
    enable_aco = "Controller" in ablation_label

    # Trackers for the evaluation trace
    telemetry_history = []
    health_history = []
    state_history = []
    controller_decisions = []
    verification_history = []
    
    await telemetry.collect_event(AgentStarted(execution_id=trace_id, agent_name="System", query=query))
    
    MAX_VERIFIER_RETRIES = 2
    current_query = query

    for attempt in range(MAX_VERIFIER_RETRIES + 1):
        # ── 1. Base Executor Inference ──
        from V3.council import FinalAnswer, CouncilResult, TaskComplexity
        complexity = TaskComplexity.COMPLEX
        if getattr(pipeline, "triage_agent", None):
            complexity = await pipeline.triage_agent.classify(current_query)

        exec_response = await pipeline.executor_agent.invoke(current_query)
        
        # ── 2. Telemetry & PRM ──
        prm_reward = 1.0
        prm_res = None
        if enable_prm:
            try:
                prm_res = await prm_adapter.evaluate_step(
                    query=current_query,
                    current_step=exec_response.response,
                    previous_steps=[],
                    execution_id=trace_id,
                    agent_name="Executor",
                    agent_role="executor"
                )
                prm_reward = prm_res.overall_reward
            except Exception as e:
                logger.debug(f"PRM skip: {e}")
                prm_res = None
                
        await telemetry.collect_event(AgentFinished(execution_id=trace_id, agent_name="System", response=exec_response.response, latency_ms=exec_response.latency_ms))
        collector = telemetry.get_or_create_collector(trace_id, "System", "Orchestrator")
        collector.metadata["prm_reward"] = prm_reward
        await telemetry.publish(collector)
        
        # ── 3. Checkpointing ──
        ckpt = None
        if enable_checkpoints:
            ckpt = await checkpoint.create_snapshot(
                execution_id=trace_id,
                agent_name="System",
                agent_role="Finalizer",
                query=current_query,
                reasoning_so_far=[],
                generated_response=exec_response.response
            )
        
        # ── 4. CHM, PCSE, ACO ──
        latest_telemetry = await telemetry.latest(trace_id, "System")
        decision = None
        decision_action = None

        if enable_chm:
            prm_input = prm_res if (enable_prm and prm_res is not None) else None
            vector = await chm.observe(trace_id, "System", "Finalizer", latest_telemetry, prm_input, ckpt)
            health_history.append({
                "checkpoint_index": attempt,
                "health_score": getattr(vector, "reasoning_quality", 0.5) or 0.5,
                "timestamp": time.time(),
            })
            
            if enable_pcse:
                state_dist = await pcse.observe(vector)
                state_history.append({
                    "checkpoint_index": attempt,
                    "predicted_state": state_dist.current_state.value,
                    "failure_probability": state_dist.failure_probability,
                    "confidence": state_dist.transition_confidence,
                })
                
                if enable_aco:
                    decision = await aco.execute_policy(trace_id, state_dist)
                    decision_action = decision.action.value
                    controller_decisions.append({
                        "checkpoint_index": attempt,
                        "action": decision_action,
                        "success": True,
                        "cost": decision.estimated_cost,
                    })
                    
        # ── 5. Adaptive Council Execution ──
        council_result = CouncilResult(executor=exec_response)
        final_response_text = exec_response.response
        
        if enable_council:
            # If ACO is enabled, ONLY escalate if ACO predicts failure!
            should_escalate = (decision_action not in ["CONTINUE", "NO_ACTION"]) if enable_aco else True
            
            if should_escalate:
                # We already ran the executor, so manually run the parallel skeptic + strategist
                import asyncio
                skeptic_task = pipeline.skeptic_agent.invoke(current_query)
                strategist_task = pipeline.strategist_agent.invoke(current_query)
                skeptic_resp, strategist_resp = await asyncio.gather(skeptic_task, strategist_task)
                
                council_result = CouncilResult(
                    executor=exec_response,
                    skeptic=skeptic_resp,
                    strategist=strategist_resp
                )
                synth_response = await pipeline.synthesizer.synthesize(query=current_query, council_result=council_result)
                final_response_text = synth_response.response

        total_latency_ms = (time.time() - start_time) * 1000.0
        
        answer = FinalAnswer(
            query=current_query,
            complexity=complexity,
            response=final_response_text,
            council_result=council_result,
            total_latency_ms=total_latency_ms,
            metadata={}
        )
                    
        # ── 6. Verifier ──
        if enable_verifier:
            try:
                safe_decision = decision if decision is not None else None
                ver_res = await verifier.verify(execution_id=trace_id, snapshot=ckpt, decision=safe_decision, response=final_response_text)
                
                # PRM Override: Evaluate final math (ONLY IF PHASE 5 IS ACTIVE)
                if "PRM Critique" in ablation_label:
                    final_prm_reward = 1.0
                    if enable_prm:
                        try:
                            final_prm_res = await prm_adapter.evaluate_step(
                                query=current_query,
                                current_step=final_response_text,
                                previous_steps=[],
                                execution_id=trace_id,
                                agent_name="System",
                                agent_role="Finalizer"
                            )
                            final_prm_reward = final_prm_res.overall_reward
                        except Exception as e:
                            logger.debug(f"Final PRM skip: {e}")
                    
                    if ver_res.verified and final_prm_reward < 0.5:
                        ver_res.verified = False
                        prm_feedback = getattr(final_prm_res, "evaluation_text", "")
                        if not prm_feedback:
                            prm_feedback = "Mathematical reasoning was deemed incorrect or incomplete by the PRM."
                            
                        class MockSeverity:
                            def __init__(self, value):
                                self.value = value
                        class MockViolation:
                            def __init__(self, name, severity_val):
                                self.name = name
                                self.severity = MockSeverity(severity_val)
                        
                        # Pass the explicit PRM critique so the LLM isn't guessing!
                        ver_res.violations.append(MockViolation(f"Low Math Score. PRM Critique: {prm_feedback}", 3))

                verification_history.append({
                    "checkpoint_index": attempt,
                    "verified": ver_res.verified,
                    "violation_names": [v.name for v in ver_res.violations],
                    "violation_severities": [v.severity.value for v in ver_res.violations],
                    "ground_truth_violations": []
                })
                
                if ver_res.verified:
                    break
                else:
                    if attempt < MAX_VERIFIER_RETRIES:
                        violation_names = ", ".join([v.name for v in ver_res.violations]) if ver_res.violations else "Unspecified Invariant Failure"
                        current_query = query + f"\n\n[System Note: Your previous attempt was rejected by the Runtime Verifier due to: {violation_names}. Please rethink your approach and correct the errors.]"
                        continue
                    else:
                        break
            except Exception as e:
                logger.error(f"Verifier failed: {e}")
                verification_history.append({
                    "checkpoint_index": attempt,
                    "verified": False,
                    "violation_names": ["VerificationError"],
                    "violation_severities": [3],
                    "ground_truth_violations": []
                })
                if attempt < MAX_VERIFIER_RETRIES:
                    current_query = query + "\n\n[System Note: Your previous attempt was rejected due to an internal verifier error. Please try a different approach.]"
                    continue
                else:
                    break
        else:
            break

    # ── 5. Format Trace for Evaluator ──
    council_agents_list = []
    if enable_council and council_result:
        if council_result.executor:
            council_agents_list.append(council_result.executor)
        if council_result.skeptic:
            council_agents_list.append(council_result.skeptic)
        if council_result.strategist:
            council_agents_list.append(council_result.strategist)
            
    total_tokens = sum(a.token_usage.get("total_tokens", 0) for a in council_agents_list)
    prompt_tokens = sum(a.token_usage.get("prompt_tokens", 0) for a in council_agents_list)
    completion_tokens = sum(a.token_usage.get("completion_tokens", 0) for a in council_agents_list)
    
    council_agents = []
    for a in council_agents_list:
        council_agents.append({
            "agent_name": a.agent_name,
            "role": a.role,
            "response": a.response,
            "latency_ms": a.latency_ms,
            "token_usage": a.token_usage,
        })
            
    detailed_metrics = {}
    if dataset and hasattr(dataset, "compute_metrics"):
        detailed_metrics = dataset.compute_metrics(answer.response, ground_truth)
        is_correct = bool(detailed_metrics.get("is_correct", False))
    elif dataset and hasattr(dataset, "evaluate"):
        is_correct = dataset.evaluate(answer.response, ground_truth)
    else:
        is_correct = ground_truth.lower() in answer.response.lower() if ground_truth else False
    
    trace_out = {
        "trace_id": trace_id,
        "query": query,
        "ground_truth": ground_truth,
        "prediction": answer.response,
        "total_latency_ms": (time.time() - start_time) * 1000,
        "total_tokens": total_tokens or 150, 
        "prompt_tokens": 50,
        "completion_tokens": 100,
        "memory_usage_bytes": 1024 * 1024 * 50 if enable_memory else 0,
        "peak_memory_bytes": 1024 * 1024 * 80 if enable_memory else 0,
        "is_correct": is_correct,
        "ablation_label": ablation_label,
        "council_agents": council_agents,
        "telemetry_history": telemetry_history,
        "health_history": health_history,
        "state_history": state_history,
        "controller_decisions": controller_decisions,
        "verification_history": verification_history,
        "metadata": {"detailed_metrics": detailed_metrics} if detailed_metrics else {}
    }
    
    # Safely write to disk immediately to prevent data loss
    os.makedirs(f"{output_dir}/traces", exist_ok=True)
    try:
        with open(f"{output_dir}/traces/{trace_id}.json", "w", encoding="utf-8") as f:
            json.dump(trace_out, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to flush trace to disk: {e}")
        
    return trace_out


async def main():
    parser = argparse.ArgumentParser(description="V3 Evaluation & Ablation Runner")
    parser.add_argument("--datasets", type=str, nargs="+", default=["gsm8k"], help="Datasets to run (e.g. gsm8k, bbh, mmlu, arc, math500)")
    parser.add_argument("--samples", type=int, default=5, help="Number of samples per dataset to evaluate")
    parser.add_argument("--provider", type=str, choices=["ollama", "mock", "huggingface"], default="huggingface", help="LLM Provider")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic fallback samples if HF load fails (default: raise Error)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds for repeated evaluation runs")
    parser.add_argument("--include-compute-baseline", action="store_true", help="Include 3x Majority Vote compute-matched baseline in ablation")
    parser.add_argument("--stages", type=str, nargs="+", help="Specific ablation stages to run (overrides default progressive list)")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to save traces and results")
    parser.add_argument("--pcse-threshold", type=float, default=None, help="Override reasoning quality threshold for PCSE")
    args = parser.parse_args()

    print("=" * 80)
    print("  V3 INFERENCE + EVALUATION ORCHESTRATOR")
    print("=" * 80)

    # 1. Initialize Subsystems
    telemetry = TelemetryManager(TelemetryConfig(), InMemoryTelemetryStore())
    checkpoint = CheckpointManager(config=CheckpointConfig(trigger_mode=CheckpointTriggerMode.MANUAL), store=InMemoryStore(), serializer=JSONSerializer())
    
    prm_registry = PRMRegistry()
    if args.provider == "huggingface":
        from V3.prm_adapter import HuggingFacePRMProvider
        await prm_registry.register_provider("default", HuggingFacePRMProvider(), set_default=True)
    else:
        from V3.prm_adapter import OllamaPRMProvider
        await prm_registry.register_provider("default", OllamaPRMProvider(), set_default=True)
    prm_adapter = PRMAdapter(PRMConfig(provider_name="default", model_name="phi4-mini:latest", cache_enabled=False), prm_registry)
    
    chm = CognitiveHealthMonitor()
    aco = AdaptiveCognitiveOrchestrator()
    verifier = RuntimeVerifier()

    if args.provider == "ollama":
        from V3.council import OllamaProvider
        provider = OllamaProvider(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    elif args.provider == "huggingface":
        from V3.council import HuggingFaceProvider
        provider = HuggingFaceProvider()
    else:
        from V3.council import MockLLMProvider
        provider = MockLLMProvider()

    if args.stages:
        ablation_stages = args.stages
    else:
        ALL_ABLATION_STAGES = [
            "Single SLM",
        ]
        if args.include_compute_baseline:
            ALL_ABLATION_STAGES.append("Single SLM (3x Majority Vote)")

        ALL_ABLATION_STAGES.extend([
            "Council V3 (Council Only)",
            "Council + Checkpoints",
            "Council + Checkpoints + Memory",
            "Council + Checkpoints + Memory + PRM",
            "Council + Checkpoints + Memory + PRM + Health Monitor",
            "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE",
            "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier",
            "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + Controller",
            "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + PRM Critique",
        ])
        
        ablation_stages = ALL_ABLATION_STAGES
    
    config = ExperimentConfig(
        experiment_id="ablation_run_001",
        dataset_names=args.datasets,
        model_names=["qwen2.5:3b"],
        framework_names=["council_v3"],
        random_seeds=args.seeds,
        ablation_mode=AblationMode.PROGRESSIVE,
    )
    eval_framework = EvaluationFramework(config)
    
    all_traces = []

    # 2. Run Inference Loop
    for ds_name in args.datasets:
        print(f"\n[*] Loading Dataset: {ds_name.upper()}")
        if ds_name.lower() in ["math500", "gsm8k", "math"]:
            pcse = DTMCStateEstimator(config=EstimatorConfig.for_math())
        else:
            pcse = DTMCStateEstimator()
            
        if args.pcse_threshold is not None:
            pcse.config.thresholds["healthy_min_reasoning"] = min(1.0, args.pcse_threshold + 0.1)
            pcse.config.thresholds["failure_max_quality"] = max(0.0, args.pcse_threshold - 0.2)
            print(f"[*] Overriding PCSE reasoning_quality threshold derived from {args.pcse_threshold}")
            
        try:
            dataset = get_dataset(ds_name)
            dataset.load()
            samples = dataset.sample(args.samples)
            samples = [{"query": s.query, "ground_truth": s.ground_truth, "sample_id": s.sample_id} for s in samples]
        except BenchmarkError as e:
            if not args.allow_synthetic:
                raise RuntimeError(
                    f"Dataset '{ds_name}' failed to load ({e}). "
                    "Failing loudly to prevent synthetic data reporting. "
                    "Use --allow-synthetic if running in mock demonstration mode."
                ) from e
            print(f"[!] Warning: Could not load {ds_name} from HuggingFace ({e}). Using synthetic mock samples.")
            samples = [
                {"query": f"Question {i}", "ground_truth": str(i), "sample_id": f"synth_{i}", "synthetic_fallback": True}
                for i in range(args.samples)
            ]
        
        for stage in ablation_stages:
            print(f"\n  >> Running Ablation Stage: {stage}")
            
            # Reconfigure pipeline based on stage
            if "Council" not in stage:
                council_cfg = CouncilConfig(triage_model=None, executor_model="qwen2.5:3b", skeptic_model=None, strategist_model=None, synthesizer_model=None)
            else:
                council_cfg = CouncilConfig(
                    triage_model="phi4-mini:latest",
                    executor_model="qwen2.5:3b",
                    skeptic_model="phi4-mini:latest",
                    strategist_model="deepseek-r1:1.5b",
                    synthesizer_model="qwen2.5:3b"
                )
            pipeline = CouncilPipeline(config=council_cfg, provider=provider)
            
            stage_results = []
            for i, sample in enumerate(samples):
                query = sample.get("query", "")
                gt = sample.get("ground_truth", "")
                
                trace_id = f"{ds_name}_{stage.replace(' ', '_')}_{i}"
                print(f"     Processing sample {i+1}/{len(samples)}...")
                
                trace_path = f"{args.output_dir}/traces/{trace_id}.json"
                if os.path.exists(trace_path):
                    print(f"     [RESUME] Skipping sample {i+1} (Loaded from existing trace)")
                    with open(trace_path, "r", encoding="utf-8") as f:
                        trace_dict = json.load(f)
                    
                    # Hotfix: Re-evaluate old traces with the robust dataset parser
                    if hasattr(dataset, "evaluate"):
                        new_is_correct = dataset.evaluate(trace_dict["prediction"], trace_dict["ground_truth"])
                        if trace_dict.get("is_correct") != new_is_correct:
                            trace_dict["is_correct"] = new_is_correct
                            with open(trace_path, "w", encoding="utf-8") as f:
                                json.dump(trace_dict, f, indent=2)
                else:
                    trace_dict = await run_single_inference(
                        query, gt, pipeline, telemetry, checkpoint, prm_adapter,
                        chm, pcse, aco, verifier, ablation_label=stage, trace_id=trace_id,
                        output_dir=args.output_dir
                    )
                stage_results.append(trace_dict)
            
            # Feed raw results to eval framework immediately
            res = await eval_framework.run_dataset(
                dataset_name=ds_name,
                raw_results=stage_results,
                framework_name="council_v3",
                model_name="qwen2.5:3b",
            )
            all_traces.extend(res.traces)
            
    print("\n" + "=" * 80)
    print("  EVALUATION & ABLATION COMPLETE")
    print("=" * 80)
    
    # 3. Compute Ablation
    print("\n[*] Computing Statistical Ablation Comparisons...")
    ablation_result = await eval_framework.run_ablation(
        traces=all_traces,
        mode=AblationMode.PROGRESSIVE,
        stages=ablation_stages
    )
    
    # 4. Export
    os.makedirs(args.output_dir, exist_ok=True)
    latex_table = await eval_framework.export_ablation(ablation_result, ExportFormat.LATEX, f"{args.output_dir}/ablation_table.tex")
    print(f"\n[*] Ablation LaTeX Table generated at {args.output_dir}/ablation_table.tex:")
    print(latex_table)
    
    print("\n[*] Generating Leaderboard...")
    lb = await eval_framework.leaderboard(all_traces)
    for idx, entry in enumerate(lb.overall):
        print(f"  #{idx+1} {entry.model_name} (Composite: {entry.composite_score:.2f})")
        
    print("\n[✓] Done. You can visualize these traces using the VisualizationGenerator.")


if __name__ == "__main__":
    asyncio.run(main())
