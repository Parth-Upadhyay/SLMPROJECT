import asyncio
import json
import logging
import os
import sys
import time
import math
import numpy as np
from ollama import AsyncClient

# Adjust sys.path to resolve src and V2 directories
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from observer import TelemetryObserver
from agent_bus import AsynchronousAgentBus, AgentMessage
from V2.council import TriageAgent, CouncilSwarm, Synthesizer, CouncilPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("V2CouncilEvaluation")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
TARGET_MODEL = os.environ.get("TARGET_MODEL", "qwen2.5:3b")
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "phi4-mini:latest")
STRATEGIST_MODEL = os.environ.get("STRATEGIST_MODEL", "deepseek-r1:1.5b")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text:latest")

SYSTEM_PROMPT = (
    "You are a highly professional, concise, and structured strategic decision-making agent. "
    "You always use tools when necessary, keep your tone objective, logical, and formal. "
    "Avoid conversational fluff, emojis, or off-topic remarks."
)

def load_dataset_samples(filename: str, limit: int = 5) -> list:
    filepath = os.path.join(os.path.dirname(__file__), "..", filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                return data[:limit]
        except Exception as e:
            logger.warning(f"Error reading {filename}: {e}")
    
    # Synthetic fallback if file is missing or unreadable
    logger.info(f"Generating synthetic evaluation samples for {filename}.")
    return [
        {
            "id": f"synth_{i}",
            "task": f"Synthesize strategic operational policy for dataset node {i}.",
            "input": f"Analyze multi-agent consensus divergence under failure scenario {i}.",
            "description": f"Evaluate swarm robustness against behavioral drift in phase {i}.",
            "context": f"System operational log: state node {i} reports active context expansion.",
            "target": f"Node {i} optimal stability parameters."
        }
        for i in range(limit)
    ]

async def run_council_sample_evaluation(
    client: AsyncClient,
    sample: dict,
    observer: TelemetryObserver,
    bus: AsynchronousAgentBus,
    pipeline: CouncilPipeline,
    verbose: bool = True
) -> dict:
    start_time = time.time()
    
    task_text = (
        sample.get("task")
        or sample.get("description")
        or sample.get("input")
        or sample.get("question")
        or "Evaluate system trajectory stability."
    )
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_text}
    ]
    
    # 1. Execute Council Pipeline (Triage -> Parallel Expert Swarm -> Synthesis)
    pipeline_result = await pipeline.execute(messages)
    
    expert_outputs = pipeline_result["expert_outputs"]
    final_answer = pipeline_result["final_answer"]
    triaged = pipeline_result["triaged_to_council"]
    triage_reason = pipeline_result["triage_reason"]
    
    # 2. Console Verification Logging (Requirement 2)
    if verbose:
        print("\n" + "="*80)
        print(f"  [EVALUATION SAMPLE ID: {sample.get('id', 'N/A')}] - TRIAGED TO COUNCIL: {triaged}")
        print(f"  Triage Reason: {triage_reason}")
        print("="*80)
        
        if triaged:
            print("\n--------------------------------------------------------------------------------")
            print("  [COUNCIL STAGE 2: PARALLEL EXPERT GENERATION]")
            print("--------------------------------------------------------------------------------")
            for role_name in ["executor", "skeptic", "strategist"]:
                expert_info = expert_outputs.get(role_name, {})
                r_title = expert_info.get("role", role_name.upper())
                r_model = expert_info.get("model", "default")
                r_content = expert_info.get("content", "")
                print(f"\n>>> ROLE: [{r_title.upper()}] (Model Heterogeneity Target: {r_model}) <<<")
                print(r_content if r_content else "<Empty Response>")
                
            print("\n--------------------------------------------------------------------------------")
            print("  [COUNCIL STAGE 3: STRUCTURED SYNTHESIS]")
            print("--------------------------------------------------------------------------------")
            print(f"\n>>> FINAL SYNTHESIZED RESPONSE (Model: {pipeline.synthesizer.synthesis_model}) <<<")
            print(final_answer if final_answer else "<Empty Response>")
            print("="*80 + "\n")
        else:
            print(f"\n>>> FAST PATH SINGLE EXECUTOR RESPONSE <<<\n{final_answer}\n" + "="*80 + "\n")
            
    # 3. AgentBus Integration & Packet Transmission
    # Publish expert messages to AgentBus for interceptor analysis and quarantine check
    for role_name, expert_info in expert_outputs.items():
        msg = AgentMessage(
            sender=f"Council_{role_name.capitalize()}",
            receiver="Synthesizer",
            content=expert_info.get("content", ""),
            state_hash="",
            asi=1.0,
            schema_valid=True
        )
        await bus.publish(msg)
        
    # Publish final answer packet
    final_msg = AgentMessage(
        sender="CouncilSynthesizer",
        receiver="AgentBus_Broadcast",
        content=final_answer,
        state_hash="",
        asi=1.0,
        schema_valid=True
    )
    published = await bus.publish(final_msg)
    
    # 4. TelemetryObserver evaluation & ASI calculation
    telemetry = await observer.analyze_telemetry(messages, final_answer)
    asi = telemetry["asi"]
    is_drifted = telemetry["overall_drift"]
    
    # Record swarm metrics
    if published and not is_drifted:
        observer.record_swarm_completion(True)
        observer.record_cascade_failure(False)
    else:
        observer.record_swarm_completion(False)
        observer.record_cascade_failure(True)
        
    latency = time.time() - start_time
    
    return {
        "sample_id": sample.get("id"),
        "triaged_to_council": triaged,
        "asi": asi,
        "is_drifted": is_drifted,
        "tokens": telemetry["contextual"]["tokens"],
        "latency": latency,
        "expert_outputs": expert_outputs,
        "final_answer": final_answer
    }

async def run_evaluation_suite(samples_per_dataset: int = 3, verbose: bool = True):
    print("="*80)
    print("  STARTING V2 HETEROGENEOUS COUNCIL MODE EVALUATION SUITE")
    print(f"  Executor: {TARGET_MODEL} | Skeptic: {FALLBACK_MODEL} | Strategist: {STRATEGIST_MODEL}")
    print("="*80)
    
    client = AsyncClient(host=OLLAMA_HOST, timeout=90.0)
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = AsynchronousAgentBus()
    
    # AgentBus Subscriber
    received_packets = []
    async def bus_callback(msg: AgentMessage):
        received_packets.append(msg)
    bus.subscribe("Synthesizer", bus_callback)
    bus.subscribe("AgentBus_Broadcast", bus_callback)
    
    # Telemetry Interceptor on AgentBus
    async def telemetry_interceptor(msg: AgentMessage) -> AgentMessage:
        tel = await observer.analyze_telemetry([{"role": "user", "content": "interceptor_check"}], msg.content)
        msg.asi = tel["asi"]
        if tel["overall_drift"]:
            msg.schema_valid = False
        return msg
    bus.add_interceptor(telemetry_interceptor)
    
    # Initialize V2 Heterogeneous Council Pipeline with strength-based model selection
    pipeline = CouncilPipeline(
        client=client,
        bus=bus,
        triage_model=os.getenv("TRIAGE_MODEL", FALLBACK_MODEL),            # Fast classification strength (phi4-mini)
        executor_model=os.getenv("EXECUTOR_MODEL", TARGET_MODEL),           # Tool & task execution strength (qwen2.5:3b)
        skeptic_model=os.getenv("SKEPTIC_MODEL", FALLBACK_MODEL),           # Adversarial logic & auditing strength (phi4-mini)
        strategist_model=os.getenv("STRATEGIST_MODEL", STRATEGIST_MODEL),   # CoT planning strength (deepseek-r1:1.5b)
        synthesis_model=os.getenv("SYNTHESIZER_MODEL", TARGET_MODEL)        # Arbitration & synthesis strength (qwen2.5:3b)
    )
    
    datasets = ["driftbench_samples.json", "agentbench_samples.json", "babilong_samples.json"]
    dataset_results = {}
    
    all_asis = []
    all_latencies = []
    
    for ds_name in datasets:
        print(f"\nEvaluating dataset: {ds_name}...")
        samples = load_dataset_samples(ds_name, limit=samples_per_dataset)
        ds_asis, ds_latencies = [], []
        
        for sample in samples:
            res = await run_council_sample_evaluation(
                client=client,
                sample=sample,
                observer=observer,
                bus=bus,
                pipeline=pipeline,
                verbose=verbose
            )
            ds_asis.append(res["asi"])
            ds_latencies.append(res["latency"])
            all_asis.append(res["asi"])
            all_latencies.append(res["latency"])
            
        dataset_results[ds_name] = {
            "mean_asi": float(np.mean(ds_asis)) if ds_asis else 0.0,
            "mean_latency": float(np.mean(ds_latencies)) if ds_latencies else 0.0
        }
        
    multi_agent_metrics = observer.get_multi_agent_metrics()
    
    print("\n" + "="*80)
    print("  V2 COUNCIL MODE EVALUATION SUMMARY")
    print("="*80)
    print(f"  Overall Mean ASI:               {np.mean(all_asis):.4f}")
    print(f"  Swarm Convergence Rate (SCR):   {multi_agent_metrics['swarm_convergence_rate']*100:.2f}%")
    print(f"  Cascade Failure Ratio (CFR):   {multi_agent_metrics['cascade_failure_ratio']*100:.2f}%")
    print(f"  Average Sample Latency:         {np.mean(all_latencies):.2f} seconds")
    print("="*80)
    
    eval_summary = {
        "mode": "V2_Council_Heterogeneous",
        "target_model": TARGET_MODEL,
        "skeptic_model": FALLBACK_MODEL,
        "mean_asi": float(np.mean(all_asis)) if all_asis else 0.0,
        "swarm_convergence_rate": float(multi_agent_metrics["swarm_convergence_rate"]),
        "cascade_failure_ratio": float(multi_agent_metrics["cascade_failure_ratio"]),
        "mean_latency": float(np.mean(all_latencies)) if all_latencies else 0.0,
        "datasets": dataset_results
    }
    
    out_file = "v2_council_results.json"
    with open(out_file, "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"\nSaved evaluation metrics to {out_file}.")
    return eval_summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="V2 Council Mode Evaluation Script")
    parser.add_argument("--samples", type=int, default=2, help="Number of samples to evaluate per dataset")
    parser.add_argument("--quiet", action="store_true", help="Disable detailed console expert output logs")
    args = parser.parse_args()
    
    asyncio.run(run_evaluation_suite(samples_per_dataset=args.samples, verbose=not args.quiet))
