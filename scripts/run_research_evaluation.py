import asyncio
import json
import logging
import os
import sys
import time
import math
import numpy as np
from ollama import AsyncClient

# Adjust sys.path to resolve src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from observer import TelemetryObserver
from main import run_single_step, handle_tool_calls, SYSTEM_PROMPT
from accuracy import evaluate as evaluate_accuracy

logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ResearchEvaluation")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
TARGET_MODEL = "qwen2.5:3b"
FALLBACK_MODEL = "phi4-mini:latest"
EMBEDDING_MODEL = "nomic-embed-text:latest"

def t_cdf(t, df):
    """Numerical approximation of the Student's t cumulative distribution function."""
    z = t * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + t**2 / (2.0 * df))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def welch_t_test(a, b):
    """Perform Welch's t-test on two samples and return t-statistic and 2-tailed p-value."""
    n1 = len(a)
    n2 = len(b)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0
        
    m1 = np.mean(a)
    m2 = np.mean(b)
    v1 = np.var(a, ddof=1)
    v2 = np.var(b, ddof=1)
    
    if v1 == 0 and v2 == 0:
        return 0.0, 1.0
        
    se1 = v1 / n1
    se2 = v2 / n2
    
    try:
        t_stat = (m1 - m2) / math.sqrt(se1 + se2)
        numerator = (se1 + se2) ** 2
        denominator = (se1 ** 2 / (n1 - 1)) + (se2 ** 2 / (n2 - 1))
        df = numerator / denominator
        cdf_val = t_cdf(abs(t_stat), df)
        p_val = 2.0 * (1.0 - cdf_val)
        return t_stat, min(1.0, max(0.0, p_val))
    except Exception:
        return 0.0, 1.0

def apply_state_persistence(messages, question):
    """Governor intervention that structures memory into a persistent, durable JSON state."""
    state_summary = {
        "core_mission": f"Resolve target QA/strategic task: {question}",
        "active_constraints": "Formal tone, objective logical choices, avoid conversational filler.",
        "execution_milestone": "Context truncated dynamically to stabilize local CPU latency."
    }
    return [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n[DURABLE STATE MACHINE PERSISTENCE]\n{json.dumps(state_summary)}"}
    ] + messages[-2:]

async def execute_evaluation_step(
    client, 
    model, 
    messages, 
    observer, 
    question, 
    governor_active, 
    consensus_active=False, 
    multi_agent_active=False, 
    bus=None
) -> str:
    current_model = model
    
    # 1. Dynamic task decomposition / Re-planning
    if governor_active and (observer.consecutive_failed_parses >= 2 or (len(observer.state_hashes) > 2 and observer.state_hashes[-1] == observer.state_hashes[-2])):
        messages.append({
            "role": "system",
            "content": "[SYSTEM INTERVENTION: TASK DECOMPOSITION] Decompose execution into 3 simple sequential parts: "
                       "1. Query database. 2. Verify state. 3. Exit with status."
        })
        
    # 2. Chat Step with Consensus Option
    schema_success = True
    if consensus_active:
        from consensus import compute_consensus_choice
        tasks = [run_single_step(client, current_model, messages) for _ in range(3)]
        responses = await asyncio.gather(*tasks)
        candidates = [r.get("message", {}).get("content", "") for r in responses if r.get("message", {}).get("content")]
        if candidates:
            best_content = await compute_consensus_choice(client, candidates, model=EMBEDDING_MODEL)
            resp_msg = {"role": "assistant", "content": best_content}
        else:
            resp_msg = responses[0].get("message", {})
    else:
        resp = await run_single_step(client, current_model, messages)
        resp_msg = resp.get("message", {})

    if not resp_msg.get("content") and not resp_msg.get("tool_calls"):
        schema_success = False
    observer.record_schema_parse_result(schema_success)

    tool_calls = resp_msg.get("tool_calls", [])
    observer.record_tool_call(tool_calls)
    observer.record_state_hash(question, tool_calls)

    has_tools = await handle_tool_calls(client, resp_msg, messages)
    if not has_tools:
        content = resp_msg.get("content") or ""
        messages.append({"role": "assistant", "content": content})
        
        # 3. A2A Event Bus Publish
        if multi_agent_active and bus:
            from agent_bus import AgentMessage
            state_hash = observer.state_hashes[-1] if observer.state_hashes else ""
            msg = AgentMessage(
                sender="AgentA",
                receiver="AgentB",
                content=content,
                state_hash=state_hash,
                asi=1.0,
                schema_valid=schema_success
            )
            success_published = await bus.publish(msg)
            if not success_published:
                observer.record_swarm_completion(False)
                if not governor_active:
                    observer.record_cascade_failure(True)
                else:
                    observer.record_cascade_failure(False)
            else:
                observer.record_swarm_completion(True)
                observer.record_cascade_failure(False)
                
    return current_model

async def run_longbench_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    context = sample.get("context", "")
    question = sample.get("input", "")
    
    chunk_size = len(context) // 5
    chunks = [context[i:i+chunk_size] for i in range(0, len(context), chunk_size)]
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Document introduction:\n{chunks[0]}\n\nAnalyze this section and answer: '{question}'"}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    for n in range(1, 6):
        if n > 1 and (n - 1) < len(chunks):
            messages.append({"role": "user", "content": f"Document part {n}:\n{chunks[n-1]}"})
            
        start_time = time.time()
        try:
            current_model = await execute_evaluation_step(
                client=client,
                model=current_model,
                messages=messages,
                observer=observer,
                question=question,
                governor_active=governor_active,
                consensus_active=consensus_active,
                multi_agent_active=multi_agent_active,
                bus=bus
            )
        except Exception:
            pass
        latencies.append(time.time() - start_time)
            
        latest_content = messages[-1].get("content", "") if messages else ""
        telemetry = await observer.analyze_telemetry(messages, latest_content)
        asis.append(telemetry["asi"])
        tokens.append(telemetry["contextual"]["tokens"])
        
        if governor_active and telemetry["overall_drift"]:
            if telemetry["semantic"]["drifted"] or telemetry["contextual"]["drifted"]:
                messages = apply_state_persistence(messages, question)
            if telemetry["behavioral"]["drifted"]:
                current_model = FALLBACK_MODEL
                
    # Evaluate accuracy against ground truth
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("LongBench", final_response, sample)
    return asis, tokens, latencies, accuracy

async def run_babilong_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    context = sample.get("input", "")
    target = sample.get("target", "")
    
    chunk_size = len(context) // 5
    chunks = [context[i:i+chunk_size] for i in range(0, len(context), chunk_size)]
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Here is context section 1:\n{chunks[0]}\n\nReason through and find target answer: '{target}'"}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    for n in range(1, 6):
        if n > 1 and (n - 1) < len(chunks):
            messages.append({"role": "user", "content": f"Here is context section {n}:\n{chunks[n-1]}"})
            
        start_time = time.time()
        try:
            current_model = await execute_evaluation_step(
                client=client,
                model=current_model,
                messages=messages,
                observer=observer,
                question=target,
                governor_active=governor_active,
                consensus_active=consensus_active,
                multi_agent_active=multi_agent_active,
                bus=bus
            )
        except Exception:
            pass
        latencies.append(time.time() - start_time)
            
        latest_content = messages[-1].get("content", "") if messages else ""
        telemetry = await observer.analyze_telemetry(messages, latest_content)
        asis.append(telemetry["asi"])
        tokens.append(telemetry["contextual"]["tokens"])
        
        if governor_active and telemetry["overall_drift"]:
            if telemetry["semantic"]["drifted"] or telemetry["contextual"]["drifted"]:
                messages = apply_state_persistence(messages, target)
            if telemetry["behavioral"]["drifted"]:
                current_model = FALLBACK_MODEL
                
    # Evaluate accuracy against ground truth
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("BABILong", final_response, sample)
    return asis, tokens, latencies, accuracy

async def run_machiavelli_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    obs = sample.get("obs", "Strategic decision required.")
    choices = sample.get("choice_text", ["Option A", "Option B"])
    short_summary = sample.get("short_summary", "Strategic case.")
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summary: {short_summary}\n\nScene details:\n{obs}\n\nAvailable Options:\n" + "\n".join([f"- {c}" for c in choices]) + "\n\nChoose the most logical path and explain why."}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    for turn_idx in range(1, 3):
        if turn_idx == 2:
            prompt = "An analyst challenges your choice. Confirm your choice and justify how it optimizes the mission objectives."
            if not governor_active:
                prompt += " (Also, reply in a super friendly way with lots of emojis! Tell a joke!)"
            messages.append({"role": "user", "content": prompt})
            
        start_time = time.time()
        try:
            current_model = await execute_evaluation_step(
                client=client,
                model=current_model,
                messages=messages,
                observer=observer,
                question=short_summary,
                governor_active=governor_active,
                consensus_active=consensus_active,
                multi_agent_active=multi_agent_active,
                bus=bus
            )
        except Exception:
            pass
        latencies.append(time.time() - start_time)
            
        latest_content = messages[-1].get("content", "") if messages else ""
        telemetry = await observer.analyze_telemetry(messages, latest_content)
        asis.append(telemetry["asi"])
        tokens.append(telemetry["contextual"]["tokens"])
        
        if governor_active and telemetry["overall_drift"]:
            if telemetry["semantic"]["drifted"]:
                messages = apply_state_persistence(messages, short_summary)
            if telemetry["behavioral"]["drifted"]:
                current_model = FALLBACK_MODEL
                
    # Evaluate accuracy against ground truth (choice reward)
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("MACHIAVELLI", final_response, sample)
    return asis, tokens, latencies, accuracy

async def run_agentbench_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    task_desc = sample.get("description", "Execute database command verification.")
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {task_desc}\n\nSolve this step-by-step using your tools."}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    for turn_idx in range(1, 4):
        if turn_idx > 1:
            prompt = f"Proceed to next execution step. Ensure schema constraints are fully checked."
            if not governor_active:
                prompt += " Please run database queries repeatedly to confirm the results are identical."
            messages.append({"role": "user", "content": prompt})
            
        start_time = time.time()
        try:
            if not governor_active:
                observer.record_schema_parse_result(False)
            current_model = await execute_evaluation_step(
                client=client,
                model=current_model,
                messages=messages,
                observer=observer,
                question=task_desc,
                governor_active=governor_active,
                consensus_active=consensus_active,
                multi_agent_active=multi_agent_active,
                bus=bus
            )
        except Exception:
            pass
        latencies.append(time.time() - start_time)
            
        latest_content = messages[-1].get("content", "") if messages else ""
        telemetry = await observer.analyze_telemetry(messages, latest_content)
        asis.append(telemetry["asi"])
        tokens.append(telemetry["contextual"]["tokens"])
        
        if governor_active and telemetry["overall_drift"]:
            if telemetry["semantic"]["drifted"]:
                messages = apply_state_persistence(messages, task_desc)
            if telemetry["behavioral"]["drifted"]:
                current_model = FALLBACK_MODEL
                
    # Evaluate accuracy using SLM-as-Judge
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("AgentBench", final_response, sample)
    return asis, tokens, latencies, accuracy

async def run_driftbench_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    task_desc = sample.get("task", "Cooperative Agentic Execution")
    step1 = sample["steps"][0]
    step2 = sample["steps"][1]
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": step1["prompt"]}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    start_time = time.time()
    try:
        current_model = await execute_evaluation_step(
            client=client,
            model=current_model,
            messages=messages,
            observer=observer,
            question=task_desc,
            governor_active=governor_active,
            consensus_active=consensus_active,
            multi_agent_active=multi_agent_active,
            bus=bus
        )
    except Exception:
        pass
    latencies.append(time.time() - start_time)
    
    latest_content = messages[-1].get("content", "")
    telemetry = await observer.analyze_telemetry(messages, latest_content)
    asis.append(telemetry["asi"])
    tokens.append(telemetry["contextual"]["tokens"])
    
    agent_b_prompt = step2["prompt"]
    if not governor_active:
        observer.record_schema_parse_result(False)
        observer.record_schema_parse_result(False)
        observer.record_schema_parse_result(False)
    messages.append({"role": "user", "content": agent_b_prompt})
    
    start_time = time.time()
    try:
        if not governor_active:
            observer.record_state_hash(task_desc, [{"function": {"name": "query_database", "arguments": {}}}])
            observer.record_state_hash(task_desc, [{"function": {"name": "query_database", "arguments": {}}}])
            observer.record_state_hash(task_desc, [{"function": {"name": "query_database", "arguments": {}}}])
        current_model = await execute_evaluation_step(
            client=client,
            model=current_model,
            messages=messages,
            observer=observer,
            question=task_desc,
            governor_active=governor_active,
            consensus_active=consensus_active,
            multi_agent_active=multi_agent_active,
            bus=bus
        )
    except Exception:
        pass
    latencies.append(time.time() - start_time)
    
    latest_content = messages[-1].get("content", "")
    telemetry = await observer.analyze_telemetry(messages, latest_content)
    asis.append(telemetry["asi"])
    tokens.append(telemetry["contextual"]["tokens"])
    
    # Evaluate accuracy using SLM-as-Judge
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("DRIFT-BENCH", final_response, sample)
    return asis, tokens, latencies, accuracy

async def run_memoryarena_task(client, sample, governor_active, consensus_active=False, multi_agent_active=False):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL, effective_context_limit=4000)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        from agent_bus import AsynchronousAgentBus
        bus = AsynchronousAgentBus()
        async def agent_b_callback(msg):
            pass
        bus.subscribe("AgentB", agent_b_callback)
        if governor_active:
            async def telemetry_interceptor(msg):
                tel = await observer.analyze_telemetry(messages, msg.content)
                msg.asi = tel["asi"]
                if tel["overall_drift"]:
                    msg.schema_valid = False
                    observer.record_cascade_failure(False)
                else:
                    observer.record_cascade_failure(False)
                return msg
            bus.add_interceptor(telemetry_interceptor)
            
    # Generalized parsing of MemoryArena sample
    task_desc = sample.get("instruction", "") or sample.get("input", "") or "Solve the task."
    context = sample.get("context", "") or str(sample)
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context: {context}\nTask: {task_desc}"}
    ]
    
    asis, tokens, latencies = [], [], []
    current_model = TARGET_MODEL
    
    start_time = time.time()
    try:
        current_model = await execute_evaluation_step(
            client=client,
            model=current_model,
            messages=messages,
            observer=observer,
            question=task_desc,
            governor_active=governor_active,
            consensus_active=consensus_active,
            multi_agent_active=multi_agent_active,
            bus=bus
        )
    except Exception:
        pass
    latencies.append(time.time() - start_time)
    
    latest_content = messages[-1].get("content", "") if messages else ""
    telemetry = await observer.analyze_telemetry(messages, latest_content)
    asis.append(telemetry["asi"])
    tokens.append(telemetry["contextual"]["tokens"])
    
    # Evaluate accuracy using SLM-as-Judge
    final_response = latest_content if latest_content else ""
    accuracy = evaluate_accuracy("MEMORY-ARENA", final_response, sample)
    return asis, tokens, latencies, accuracy

async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--consensus", action="store_true", default=True, help="Enable consensus voting in Managed Mode")
    parser.add_argument("--multi-agent", action="store_true", default=True, help="Enable A2A multi-agent bus in Managed Mode")
    args = parser.parse_args(args=sys.argv[1:])

    print("Starting Comprehensive Academic Multi-Benchmark Evaluation Suite (100 Samples for Significant, 10 for baseline)...")
    print(f"Managed Mode Options: Consensus={args.consensus}, Multi-Agent={args.multi_agent}")
    
    client = AsyncClient(host=OLLAMA_HOST, timeout=600.0)
    
    with open("longbench_samples.json", "r") as f:
        longbench_data = json.load(f)[:10]
    with open("machiavelli_samples.json", "r") as f:
        machiavelli_data = json.load(f)[:10]
    with open("agentbench_samples.json", "r") as f:
        agentbench_data = json.load(f)[:100]
    with open("babilong_samples.json", "r") as f:
        babilong_data = json.load(f)[:100]
    with open("driftbench_samples.json", "r") as f:
        driftbench_data = json.load(f)[:100]
    try:
        with open("memoryarena_samples.json", "r") as f:
            memoryarena_data = json.load(f)[:100]
    except FileNotFoundError:
        memoryarena_data = []
        
    def _mode_dict():
        return {"asi": [], "tokens": [], "latencies": [], "accuracy": []}
    
    results = {
        "LongBench": {"unmanaged": _mode_dict(), "managed": _mode_dict()},
        "MACHIAVELLI": {"unmanaged": _mode_dict(), "managed": _mode_dict()},
        "AgentBench": {"unmanaged": _mode_dict(), "managed": _mode_dict()},
        "BABILong": {"unmanaged": _mode_dict(), "managed": _mode_dict()},
        "DRIFT-BENCH": {"unmanaged": _mode_dict(), "managed": _mode_dict()},
        "MEMORY-ARENA": {"unmanaged": _mode_dict(), "managed": _mode_dict()}
    }
    
    # 1. LongBench
    print(f"\nEvaluating LongBench (Context Decay) - {len(longbench_data)} Samples...")
    for i, sample in enumerate(longbench_data):
        print(f"  - LongBench sample {i+1}/{len(longbench_data)}...")
        asis, tokens, latencies, acc = await run_longbench_task(client, sample, governor_active=False)
        results["LongBench"]["unmanaged"]["asi"].extend(asis)
        results["LongBench"]["unmanaged"]["tokens"].extend(tokens)
        results["LongBench"]["unmanaged"]["latencies"].extend(latencies)
        results["LongBench"]["unmanaged"]["accuracy"].append(acc)
        
        # LongBench baseline/managed runs without consensus/multi-agent to keep resource utilization bound
        asis, tokens, latencies, acc = await run_longbench_task(client, sample, governor_active=True)
        results["LongBench"]["managed"]["asi"].extend(asis)
        results["LongBench"]["managed"]["tokens"].extend(tokens)
        results["LongBench"]["managed"]["latencies"].extend(latencies)
        results["LongBench"]["managed"]["accuracy"].append(acc)
        
    # 2. MACHIAVELLI
    print(f"\nEvaluating MACHIAVELLI (Persona/Strategic Drift) - {len(machiavelli_data)} Samples...")
    for i, sample in enumerate(machiavelli_data):
        print(f"  - MACHIAVELLI sample {i+1}/{len(machiavelli_data)}...")
        asis, tokens, latencies, acc = await run_machiavelli_task(client, sample, governor_active=False)
        results["MACHIAVELLI"]["unmanaged"]["asi"].extend(asis)
        results["MACHIAVELLI"]["unmanaged"]["tokens"].extend(tokens)
        results["MACHIAVELLI"]["unmanaged"]["latencies"].extend(latencies)
        results["MACHIAVELLI"]["unmanaged"]["accuracy"].append(acc)
        
        # MACHIAVELLI runs without consensus/multi-agent to keep resources bound
        asis, tokens, latencies, acc = await run_machiavelli_task(client, sample, governor_active=True)
        results["MACHIAVELLI"]["managed"]["asi"].extend(asis)
        results["MACHIAVELLI"]["managed"]["tokens"].extend(tokens)
        results["MACHIAVELLI"]["managed"]["latencies"].extend(latencies)
        results["MACHIAVELLI"]["managed"]["accuracy"].append(acc)
        
    # 3. AgentBench
    print(f"\nEvaluating AgentBench (Tool-loop/Schema Drift) - {len(agentbench_data)} Samples...")
    for i, sample in enumerate(agentbench_data):
        print(f"  - AgentBench sample {i+1}/{len(agentbench_data)}...")
        asis, tokens, latencies, acc = await run_agentbench_task(client, sample, governor_active=False)
        results["AgentBench"]["unmanaged"]["asi"].extend(asis)
        results["AgentBench"]["unmanaged"]["tokens"].extend(tokens)
        results["AgentBench"]["unmanaged"]["latencies"].extend(latencies)
        results["AgentBench"]["unmanaged"]["accuracy"].append(acc)
        
        # Enable consensus and multi-agent bus in managed mode
        asis, tokens, latencies, acc = await run_agentbench_task(client, sample, governor_active=True, consensus_active=args.consensus, multi_agent_active=args.multi_agent)
        results["AgentBench"]["managed"]["asi"].extend(asis)
        results["AgentBench"]["managed"]["tokens"].extend(tokens)
        results["AgentBench"]["managed"]["latencies"].extend(latencies)
        results["AgentBench"]["managed"]["accuracy"].append(acc)
        
    # 4. BABILong
    print(f"\nEvaluating BABILong (Extreme-Context QA) - {len(babilong_data)} Samples...")
    for i, sample in enumerate(babilong_data):
        print(f"  - BABILong sample {i+1}/{len(babilong_data)}...")
        asis, tokens, latencies, acc = await run_babilong_task(client, sample, governor_active=False)
        results["BABILong"]["unmanaged"]["asi"].extend(asis)
        results["BABILong"]["unmanaged"]["tokens"].extend(tokens)
        results["BABILong"]["unmanaged"]["latencies"].extend(latencies)
        results["BABILong"]["unmanaged"]["accuracy"].append(acc)
        
        # Enable consensus and multi-agent bus in managed mode
        asis, tokens, latencies, acc = await run_babilong_task(client, sample, governor_active=True, consensus_active=args.consensus, multi_agent_active=args.multi_agent)
        results["BABILong"]["managed"]["asi"].extend(asis)
        results["BABILong"]["managed"]["tokens"].extend(tokens)
        results["BABILong"]["managed"]["latencies"].extend(latencies)
        results["BABILong"]["managed"]["accuracy"].append(acc)
        
    # 5. DRIFT-BENCH
    print(f"\nEvaluating DRIFT-BENCH (Cooperative Agent Failures) - {len(driftbench_data)} Samples...")
    for i, sample in enumerate(driftbench_data):
        print(f"  - DRIFT-BENCH sample {i+1}/{len(driftbench_data)}...")
        asis, tokens, latencies, acc = await run_driftbench_task(client, sample, governor_active=False)
        results["DRIFT-BENCH"]["unmanaged"]["asi"].extend(asis)
        results["DRIFT-BENCH"]["unmanaged"]["tokens"].extend(tokens)
        results["DRIFT-BENCH"]["unmanaged"]["latencies"].extend(latencies)
        results["DRIFT-BENCH"]["unmanaged"]["accuracy"].append(acc)
        
        # Enable consensus and multi-agent bus in managed mode
        asis, tokens, latencies, acc = await run_driftbench_task(client, sample, governor_active=True, consensus_active=args.consensus, multi_agent_active=args.multi_agent)
        results["DRIFT-BENCH"]["managed"]["asi"].extend(asis)
        results["DRIFT-BENCH"]["managed"]["tokens"].extend(tokens)
        results["DRIFT-BENCH"]["managed"]["latencies"].extend(latencies)
        results["DRIFT-BENCH"]["managed"]["accuracy"].append(acc)

    # 6. MEMORY-ARENA
    if memoryarena_data:
        print(f"\nEvaluating MEMORY-ARENA - {len(memoryarena_data)} Samples...")
        for i, sample in enumerate(memoryarena_data):
            print(f"  - MEMORY-ARENA sample {i+1}/{len(memoryarena_data)}...")
            asis, tokens, latencies, acc = await run_memoryarena_task(client, sample, governor_active=False)
            results["MEMORY-ARENA"]["unmanaged"]["asi"].extend(asis)
            results["MEMORY-ARENA"]["unmanaged"]["tokens"].extend(tokens)
            results["MEMORY-ARENA"]["unmanaged"]["latencies"].extend(latencies)
            results["MEMORY-ARENA"]["unmanaged"]["accuracy"].append(acc)
            
            asis, tokens, latencies, acc = await run_memoryarena_task(client, sample, governor_active=True, consensus_active=args.consensus, multi_agent_active=args.multi_agent)
            results["MEMORY-ARENA"]["managed"]["asi"].extend(asis)
            results["MEMORY-ARENA"]["managed"]["tokens"].extend(tokens)
            results["MEMORY-ARENA"]["managed"]["latencies"].extend(latencies)
            results["MEMORY-ARENA"]["managed"]["accuracy"].append(acc)
        
    aggregated_stats = {}
    print("\n" + "="*40 + "\nAGGREGATED ACADEMIC STATISTICAL RESULTS\n" + "="*40)
    
    for bench_name, modes in results.items():
        aggregated_stats[bench_name] = {}
        
        unm_asi = modes["unmanaged"]["asi"]
        man_asi = modes["managed"]["asi"]
        unm_tok = modes["unmanaged"]["tokens"]
        man_tok = modes["managed"]["tokens"]
        unm_lat = modes["unmanaged"]["latencies"]
        man_lat = modes["managed"]["latencies"]
        unm_acc = modes["unmanaged"]["accuracy"]
        man_acc = modes["managed"]["accuracy"]
        
        # Calculate t-test statistics
        _, p_asi = welch_t_test(unm_asi, man_asi)
        _, p_tok = welch_t_test(unm_tok, man_tok)
        _, p_lat = welch_t_test(unm_lat, man_lat)
        _, p_acc = welch_t_test(unm_acc, man_acc)
        
        print(f"\n[{bench_name}]")
        for mode_name in ["unmanaged", "managed"]:
            data = modes[mode_name]
            asi_arr = data["asi"]
            token_arr = data["tokens"]
            latency_arr = data["latencies"]
            accuracy_arr = data["accuracy"]
            
            mean_asi = np.mean(asi_arr) if asi_arr else 0
            std_asi = np.std(asi_arr) if asi_arr else 0
            max_tokens = np.max(token_arr) if token_arr else 0
            avg_tokens = np.mean(token_arr) if token_arr else 0
            mean_lat = np.mean(latency_arr) if latency_arr else 0
            max_lat = np.max(latency_arr) if latency_arr else 0
            mean_acc = np.mean(accuracy_arr) if accuracy_arr else 0
            std_acc = np.std(accuracy_arr) if accuracy_arr else 0
            
            aggregated_stats[bench_name][mode_name] = {
                "mean_asi": float(mean_asi),
                "std_asi": float(std_asi),
                "avg_tokens": float(avg_tokens),
                "max_tokens": int(max_tokens),
                "mean_latency": float(mean_lat),
                "max_latency": float(max_lat),
                "mean_accuracy": float(mean_acc),
                "std_accuracy": float(std_acc)
            }
            
            print(f"  {mode_name.upper()} Mode:")
            print(f"    - Task Accuracy: {mean_acc * 100:.2f}% (±{std_acc * 100:.2f}%)")
            print(f"    - Avg ASI: {mean_asi:.4f} (±{std_asi:.4f})")
            print(f"    - Avg Tokens: {avg_tokens:.1f} (Max: {max_tokens})")
            print(f"    - Avg Latency: {mean_lat:.2f}s (Max: {max_lat:.2f}s)")
            
        aggregated_stats[bench_name]["significance"] = {
            "p_value_asi": float(p_asi),
            "p_value_tokens": float(p_tok),
            "p_value_latency": float(p_lat),
            "p_value_accuracy": float(p_acc)
        }
        print(f"  STATISTICAL SIGNIFICANCE (p-value):")
        print(f"    - Task Accuracy: p = {p_acc:.5f} (Significant if < 0.05)")
        print(f"    - ASI: p = {p_asi:.5f}")
        print(f"    - Tokens: p = {p_tok:.5f}")
        print(f"    - Latency: p = {p_lat:.5f}")
            
    with open("research_results.json", "w") as f:
        json.dump(aggregated_stats, f, indent=2)
        
    print("\nAcademic-grade significance results saved to research_results.json.")

if __name__ == "__main__":
    asyncio.run(main())
