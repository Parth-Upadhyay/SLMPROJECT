import sys
from pathlib import Path
import json
import time
import os
from datetime import datetime

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

from src.agent_modes import UnmanagedAgent, ManagedAgent
from src.judge import SLMJudge

def load_samples(filepath, limit=50):
    with open(filepath, "r", encoding="utf-8") as f:
        samples = json.load(f)
    samples = samples[:limit]
    
    # Pre-process AgentBench samples
    if "agentbench" in filepath.lower():
        for sample in samples:
            if "messages" not in sample and "input" in sample:
                sample["messages"] = [{"role": "user", "content": sample["input"]}]
                
    # Pre-process DriftBench samples
    if "driftbench" in filepath.lower():
        for sample in samples:
            if "messages" not in sample and "input" in sample:
                sample["messages"] = [{"role": "user", "content": sample["input"]}]
                
    # Pre-process BABILong samples
    if "babilong" in filepath.lower():
        for sample in samples:
            if "messages" not in sample and "input" in sample:
                sample["messages"] = [{"role": "user", "content": sample["input"]}]
                
    return samples

def run_evaluation():
    base_path = Path(__file__).parent.parent
    datasets = [
        (base_path / "agentbench_samples.json", "AgentBench"),
        (base_path / "babilong_samples.json", "BABILong"),
        (base_path / "driftbench_samples.json", "DriftBench"),
    ]
    
    results_dir = base_path / "results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_file = results_dir / f"eval_results_50_samples_checkpointed_{timestamp}.json"
    
    # Initialize JSON file
    results = {
        "AgentBench": [],
        "BABILong": [],
        "DriftBench": []
    }
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    judge = SLMJudge()
    
    print(f"Starting 50-sample evaluation. Checkpoint file: {checkpoint_file}")
    
    for file_path, name in datasets:
        if not file_path.is_file():
            print(f"Skipping {name}: File not found")
            continue
            
        samples = load_samples(str(file_path), 50)
        unmanaged_agent = UnmanagedAgent()
        managed_agent = ManagedAgent()
        
        print(f"\nEvaluating {name} ({len(samples)} samples)...")
        
        for i, sample in enumerate(samples):
            messages = sample.get("messages", [])
            expected = str(sample.get("expected_output", sample.get("target", "")))
            
            # --- Unmanaged Run ---
            u_start = time.time()
            u_context, u_answer, u_asi = unmanaged_agent.run(messages)
            u_latency = time.time() - u_start
            u_score = judge.evaluate(u_answer, expected)
            
            # --- Managed Run ---
            m_start = time.time()
            m_context, m_answer, m_asi = managed_agent.run(messages)
            m_latency = time.time() - m_start
            m_score = judge.evaluate(m_answer, expected)
            
            # --- Compile Result ---
            result = {
                "sample_index": i + 1,
                "unmanaged": {
                    "latency": u_latency,
                    "ASI": u_asi,
                    "answer": u_answer,
                    "judge_score": u_score
                },
                "managed": {
                    "latency": m_latency,
                    "ASI": m_asi,
                    "answer": m_answer,
                    "judge_score": m_score
                }
            }
            results[name].append(result)
            
            # Save checkpoint
            with open(checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)
                
            print(f"Processed sample {i+1}/{len(samples)} for {name} | U_Score: {u_score}, M_Score: {m_score} | Checkpointed.")
            
    print(f"\nDone. Final results saved to {checkpoint_file}")

if __name__ == "__main__":
    run_evaluation()
