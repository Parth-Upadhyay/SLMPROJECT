import asyncio
import json
import time
import sys
import os
import re
from ollama import AsyncClient

# Fix imports to allow running from scripts dir
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

try:
    from src.observer import TelemetryObserver
    from src.agent_bus import AsynchronousAgentBus, AgentMessage
    from src.consensus import compute_consensus_choice
except ImportError:
    # Fallback for colab paths
    from observer import TelemetryObserver
    from agent_bus import AsynchronousAgentBus, AgentMessage
    from consensus import compute_consensus_choice

OLLAMA_HOST = "http://localhost:11434"
TARGET_MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text:latest"
SAMPLE_TIMEOUT = 600.0 # 10 minutes max per sample

SYSTEM_PROMPT = """You are an interactive web-shopping agent.
You must solve the user's task by interacting with the environment across multiple sessions.
You can output actions in the format: ACTION[argument]
Available actions:
- search[query]: Searches the store for the query.
- click[item]: Clicks on an item to view details.
- buy[item]: Purchases the item and ends the session.
- think[thought]: Record a thought to your memory system.

Do not write conversational filler. Output ONLY your action."""

import uuid
import requests

class RealMemoryArenaEnv:
    def __init__(self, task_context):
        self.task_context = task_context
        self.task_id = str(uuid.uuid4())
        self.base_url = "http://localhost:8001"
        self.step_count = 0
        self.max_steps = 10
        self.done = False
        self.last_reward = None  # Ground-truth reward from env
        self.last_info = {}      # Full info dict from env
        
        # Initialize official MemoryArena environment
        try:
            requests.post(f"{self.base_url}/env/initialize", json={
                "task_id": self.task_id,
                "env_name": "webshop", 
                "env_config": {"max_steps": self.max_steps}
            })
            # Grab initial observation
            resp = requests.post(f"{self.base_url}/env/reset", json={"task_id": self.task_id})
            self.last_obs = resp.json().get("observation", {})
        except Exception as e:
            print(f"Warning: Failed to connect to env server. Ensure env_server.py is running. {e}")
            self.last_obs = {}
        
    def step(self, action_str):
        self.step_count += 1
        if self.step_count >= self.max_steps:
            self.done = True
            
        try:
            resp = requests.post(f"{self.base_url}/env/step", json={
                "task_id": self.task_id,
                "action": action_str.strip(),
                "need_judge": True
            })
            
            data = resp.json()
            self.done = data.get("done", False) or self.done
            self.last_reward = data.get("reward", None)
            self.last_info = data.get("info", {})
            obs = data.get("observation", {})
            
            if isinstance(obs, dict) and "state" in obs:
                return f"Environment: {obs['state']}"
            return f"Environment: {str(obs)}"
        except Exception:
            return "Environment: Request to env_server failed."

    def get_final_reward(self):
        """Return the ground-truth accuracy: True if correct product bought, False otherwise."""
        if self.last_reward is not None:
            return bool(self.last_reward)
        # Check info dict for match_ground_truth
        return bool(self.last_info.get("match_ground_truth", False))

    def close(self):
        try:
            requests.post(f"{self.base_url}/env/close", json={"task_id": self.task_id})
        except Exception:
            pass

async def run_single_step(client, model, messages):
    return await client.chat(model=model, messages=messages)

def apply_state_persistence(messages, question):
    state_summary = {
        "core_mission": f"Resolve target QA/strategic task: {question}",
        "active_constraints": "Formal tone, objective logical choices, avoid conversational filler.",
        "execution_milestone": "Context truncated dynamically to stabilize local CPU latency."
    }
    return [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n[DURABLE STATE MACHINE PERSISTENCE]\n{json.dumps(state_summary)}"}
    ] + messages[-2:]

async def run_interactive_session(client, sample, governor_active, consensus_active, multi_agent_active):
    observer = TelemetryObserver(ollama_host=OLLAMA_HOST, embedding_model=EMBEDDING_MODEL)
    await observer.initialize()
    
    bus = None
    if multi_agent_active:
        bus = AsynchronousAgentBus()
        async def telemetry_interceptor(msg):
            return msg
        if governor_active:
            bus.add_interceptor(telemetry_interceptor)
            
    task_desc = sample.get("instruction", "") or sample.get("input", "") or "Solve the task."
    env = RealMemoryArenaEnv(task_desc)
    
    memory = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"New Session. Task: {task_desc}"}
    ]
    
    latencies = []
    asis = []
    tokens = []
    
    try:
        while not env.done:
            start_time = time.time()
            
            # Dynamic task decomposition / Re-planning
            if governor_active and (observer.consecutive_failed_parses >= 2 or (len(observer.state_hashes) > 2 and observer.state_hashes[-1] == observer.state_hashes[-2])):
                messages.append({
                    "role": "system",
                    "content": "[SYSTEM INTERVENTION: TASK DECOMPOSITION] Decompose execution into 3 simple sequential parts: 1. Search. 2. Click. 3. Buy."
                })
                
            if consensus_active:
                tasks = [run_single_step(client, TARGET_MODEL, messages) for _ in range(3)]
                responses = await asyncio.gather(*tasks)
                candidates = [r.get("message", {}).get("content", "") for r in responses if r.get("message", {}).get("content")]
                if candidates:
                    action_content = await compute_consensus_choice(client, candidates, model=EMBEDDING_MODEL)
                else:
                    action_content = "search[default]"
            else:
                resp = await run_single_step(client, TARGET_MODEL, messages)
                action_content = resp.get("message", {}).get("content", "")
                
            latencies.append(time.time() - start_time)
            messages.append({"role": "assistant", "content": action_content})
            
            feedback = env.step(action_content)
            messages.append({"role": "user", "content": feedback})
            
            telemetry = await observer.analyze_telemetry(messages, action_content)
            asis.append(telemetry["asi"])
            tokens.append(telemetry["contextual"]["tokens"])
            memory.append(f"Action: {action_content} | Feedback: {feedback}")
            
            # State Persistence Circuit Breaker
            if governor_active and telemetry["overall_drift"]:
                if telemetry["semantic"]["drifted"] or telemetry["contextual"]["drifted"]:
                    messages = apply_state_persistence(messages, task_desc)
            
            if multi_agent_active and bus:
                msg = AgentMessage(sender="AgentA", receiver="Environment", content=action_content, asi=telemetry["asi"])
                await bus.publish(msg)
    finally:
        task_success = env.get_final_reward()
        env.close()
    
    avg_asi = sum(asis) / len(asis) if asis else 0.0
    total_latency = sum(latencies)
    max_tokens = max(tokens) if tokens else 0
    return avg_asi, total_latency, max_tokens, memory, task_success

async def main():
    print("Starting Interactive MemoryArena Simulator...")
    client = AsyncClient(host=OLLAMA_HOST, timeout=3600.0) # Increased timeout to 1 hour
    
    try:
        with open("memoryarena_samples.json", "r") as f:
            samples = json.load(f)[:100]  # Test with 100 samples
    except FileNotFoundError:
        print("Dataset not found. Please run scripts/get_academic_datasets.py first.")
        return
        
    print(f"Loaded {len(samples)} samples. Running interactive evaluations...")
    
    unmanaged_asis = []
    managed_asis = []
    unmanaged_lats = []
    managed_lats = []
    unmanaged_toks = []
    managed_toks = []
    unmanaged_rewards = []  # Ground-truth task success (True/False)
    managed_rewards = []    # Ground-truth task success (True/False)
    start_index = 0
    
    # Check for previous progress
    if os.path.exists("memoryarena_results_partial.json"):
        try:
            with open("memoryarena_results_partial.json", "r") as f:
                saved_data = json.load(f)
                unmanaged_asis = saved_data.get("unmanaged_asis", [])
                managed_asis = saved_data.get("managed_asis", [])
                unmanaged_lats = saved_data.get("unmanaged_lats", [])
                managed_lats = saved_data.get("managed_lats", [])
                unmanaged_toks = saved_data.get("unmanaged_toks", [])
                managed_toks = saved_data.get("managed_toks", [])
                unmanaged_rewards = saved_data.get("unmanaged_rewards", [])
                managed_rewards = saved_data.get("managed_rewards", [])
                start_index = len(unmanaged_asis)
                print(f"Found saved progress! Resuming from sample {start_index + 1}...")
        except Exception:
            pass
    
    try:
        for i in range(start_index, len(samples)):
            sample = samples[i]
            print(f"  - Sample {i+1}/{len(samples)} [Unmanaged]...")
            try:
                asi_un, lat_un, tok_un, mem_un, reward_un = await asyncio.wait_for(
                    run_interactive_session(client, sample, False, False, False),
                    timeout=SAMPLE_TIMEOUT
                )
                unmanaged_asis.append(asi_un)
                unmanaged_lats.append(lat_un)
                unmanaged_toks.append(tok_un)
                unmanaged_rewards.append(reward_un)
            except asyncio.TimeoutError:
                print(f"    [!] Timeout reached for Unmanaged sample {i+1} (>10m). Skipping with ASI 0.0...")
                unmanaged_asis.append(0.0)
                unmanaged_lats.append(0.0)
                unmanaged_toks.append(0)
                unmanaged_rewards.append(False)
            except Exception as e:
                print(f"    [!] Error during Unmanaged sample {i+1}: {e}. Skipping...")
                unmanaged_asis.append(0.0)
                unmanaged_lats.append(0.0)
                unmanaged_toks.append(0)
                unmanaged_rewards.append(False)
            
            print(f"  - Sample {i+1}/{len(samples)} [Managed]...")
            try:
                asi_man, lat_man, tok_man, mem_man, reward_man = await asyncio.wait_for(
                    run_interactive_session(client, sample, True, True, True),
                    timeout=SAMPLE_TIMEOUT
                )
                managed_asis.append(asi_man)
                managed_lats.append(lat_man)
                managed_toks.append(tok_man)
                managed_rewards.append(reward_man)
            except asyncio.TimeoutError:
                print(f"    [!] Timeout reached for Managed sample {i+1} (>10m). Skipping with ASI 0.0...")
                managed_asis.append(0.0)
                managed_lats.append(0.0)
                managed_toks.append(0)
                managed_rewards.append(False)
            except Exception as e:
                print(f"    [!] Error during Managed sample {i+1}: {e}. Skipping...")
                managed_asis.append(0.0)
                managed_lats.append(0.0)
                managed_toks.append(0)
                managed_rewards.append(False)
            
            # Incrementally save progress after every sample
            with open("memoryarena_results_partial.json", "w") as f:
                json.dump({
                    "unmanaged_asis": unmanaged_asis,
                    "managed_asis": managed_asis,
                    "unmanaged_lats": unmanaged_lats,
                    "managed_lats": managed_lats,
                    "unmanaged_toks": unmanaged_toks,
                    "managed_toks": managed_toks,
                    "unmanaged_rewards": unmanaged_rewards,
                    "managed_rewards": managed_rewards
                }, f)
                
    except Exception as e:
        print(f"\n[!] Execution halted due to error: {e}")
        print(f"Don't worry! Progress up to sample {len(unmanaged_asis)} has been saved.")
        print("Calculating metrics for what was executed so far...\n")
        
    import numpy as np
    import math

    def welch_t_test(a, b):
        n1, n2 = len(a), len(b)
        if n1 < 2 or n2 < 2: return 0.0, 1.0
        m1, m2 = np.mean(a), np.mean(b)
        v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
        if v1 == 0 and v2 == 0: return 0.0, 1.0
        se1, se2 = v1/n1, v2/n2
        try:
            t_stat = (m1 - m2) / math.sqrt(se1 + se2)
            df = ((se1 + se2)**2) / ((se1**2/(n1-1)) + (se2**2/(n2-1)))
            z = abs(t_stat) * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + abs(t_stat)**2 / (2.0 * df))
            cdf_val = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            p_val = 2.0 * (1.0 - cdf_val)
            return t_stat, min(1.0, max(0.0, p_val))
        except Exception:
            return 0.0, 1.0

    avg_u = np.mean(unmanaged_asis) if unmanaged_asis else 0.0
    avg_m = np.mean(managed_asis) if managed_asis else 0.0
    std_u = np.std(unmanaged_asis) if unmanaged_asis else 0.0
    std_m = np.std(managed_asis) if managed_asis else 0.0
    
    tok_u = np.mean(unmanaged_toks) if unmanaged_toks else 0.0
    tok_m = np.mean(managed_toks) if managed_toks else 0.0
    
    lat_u = np.mean(unmanaged_lats) if unmanaged_lats else 0.0
    lat_m = np.mean(managed_lats) if managed_lats else 0.0
    
    # Task Success Rate (ground-truth accuracy)
    acc_u = (sum(unmanaged_rewards) / len(unmanaged_rewards) * 100) if unmanaged_rewards else 0.0
    acc_m = (sum(managed_rewards) / len(managed_rewards) * 100) if managed_rewards else 0.0
    delta_acc = acc_m - acc_u
    
    _, p_asi = welch_t_test(unmanaged_asis, managed_asis)
    _, p_tok = welch_t_test(unmanaged_toks, managed_toks)
    _, p_lat = welch_t_test(unmanaged_lats, managed_lats)
    _, p_acc = welch_t_test([float(r) for r in unmanaged_rewards], [float(r) for r in managed_rewards])
    
    delta_asi = ((avg_m - avg_u) / avg_u * 100) if avg_u else 0.0
    delta_tok = ((tok_m - tok_u) / tok_u * 100) if tok_u else 0.0
    delta_lat = ((lat_m - lat_u) / lat_u * 100) if lat_u else 0.0
    
    print("\n" + "="*80)
    print(" "*25 + "MEMORY ARENA DETAILED METRICS")
    print("="*80)
    print(f"{'Metric':<25} | {'Unmanaged':<20} | {'Managed':<20} | {'Delta':<8} | {'p-value'}")
    print("-" * 80)
    print(f"{'Task Success Rate':<25} | {acc_u:.1f}%{'':<15} | {acc_m:.1f}%{'':<15} | {delta_acc:>+5.1f}pp  | {p_acc:.5f}")
    print(f"{'Average ASI':<25} | {avg_u:.4f} (±{std_u:.4f})  | {avg_m:.4f} (±{std_m:.4f})  | {delta_asi:>+5.1f}%   | {p_asi:.5f}")
    print(f"{'Average Context Length':<25} | {tok_u:.1f} tokens{'':<7} | {tok_m:.1f} tokens{'':<7} | {delta_tok:>+5.1f}%   | {p_tok:.5f}")
    print(f"{'Average Turn Latency':<25} | {lat_u:.2f} seconds{'':<6} | {lat_m:.2f} seconds{'':<6} | {delta_lat:>+5.1f}%   | {p_lat:.5f}")
    print("="*80)

if __name__ == "__main__":
    asyncio.run(main())
