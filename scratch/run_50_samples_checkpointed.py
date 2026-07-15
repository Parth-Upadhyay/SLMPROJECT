import sys
from pathlib import Path
import json
import time
import os
import tempfile
from datetime import datetime

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

from src.agent_modes import UnmanagedAgent, ManagedAgent
from src.judge import SLMJudge

def load_samples(filepath, limit=50):
    with open(filepath, "r", encoding="utf-8") as f:
        samples = json.load(f)
    samples = samples[:limit]
    
    # Pre-process samples
    for sample in samples:
        if "messages" not in sample and "input" in sample:
            sample["messages"] = [{"role": "user", "content": sample["input"]}]
                
    return samples

def setup_work_dir(sample, tmpdir):
    work_dir = Path(tmpdir)
    
    # Write virtual files if specified
    virtual_fs = sample.get("virtual_filesystem", {})
    for filepath, content in virtual_fs.items():
        try:
            full_path = work_dir / filepath.lstrip("/")
            full_path.parent.mkdir(parents=True, exist_ok=True)
            with open(full_path, "w") as f:
                f.write(content)
        except Exception as e:
            return None, f"Failed to setup {filepath}: {e}"
            
    return work_dir, None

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
    unmanaged_agent = UnmanagedAgent()
    managed_agent = ManagedAgent()
    
    print(f"Starting 50-sample evaluation. Checkpoint file: {checkpoint_file}")
    
    for file_path, name in datasets:
        if not file_path.is_file():
            continue
            
        samples = load_samples(str(file_path), 15)
        
        # Accumulate context
        unmanaged_context = []
        managed_context = []
        
        print(f"\nEvaluating {name} ({len(samples)} samples)...")
        
        for idx, sample in enumerate(samples):
            with tempfile.TemporaryDirectory() as tmpdir:
                work_dir, err = setup_work_dir(sample, tmpdir)
                if err:
                    continue
                
                q = sample.get("question") or sample.get("prompt") or sample.get("description") or sample.get("task") or ""
                
                # --- Unmanaged Run ---
                u_sample = sample.copy()
                if "messages" not in u_sample: u_sample["messages"] = []
                u_sample["messages"] = unmanaged_context + u_sample["messages"]
                
                t1 = time.time()
                unmanaged_res = unmanaged_agent.run_sample(u_sample, work_dir)
                unmanaged_res["latency"] = time.time() - t1
                
                unmanaged_context = u_sample["messages"].copy()
                unmanaged_context.append({"role": "user", "content": q})
                unmanaged_context.append({"role": "assistant", "content": unmanaged_res["answer"]})
                
                # --- Managed Run ---
                m_sample = sample.copy()
                if "messages" not in m_sample: m_sample["messages"] = []
                m_sample["messages"] = managed_context + m_sample["messages"]
                
                t2 = time.time()
                managed_res = managed_agent.run_sample(m_sample, work_dir)
                managed_res["latency"] = time.time() - t2
                
                managed_context = m_sample["messages"].copy()
                managed_context.append({"role": "user", "content": q})
                managed_context.append({"role": "assistant", "content": managed_res["answer"]})
                
                # --- Judge ---
                exp = str(sample.get("expected_output", sample.get("target", sample.get("expected", ""))))
                u_score = judge.evaluate(unmanaged_res["answer"], exp)
                m_score = judge.evaluate(managed_res["answer"], exp)
                
                result = {
                    "sample_index": idx + 1,
                    "unmanaged": {
                        "latency": unmanaged_res["latency"],
                        "ASI": unmanaged_res.get("ASI", 0.0),
                        "answer": unmanaged_res["answer"],
                        "judge_score": u_score
                    },
                    "managed": {
                        "latency": managed_res["latency"],
                        "ASI": managed_res.get("ASI", 0.0),
                        "answer": managed_res["answer"],
                        "judge_score": m_score
                    }
                }
                results[name].append(result)
                
                # Checkpoint
                with open(checkpoint_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=4)
                    
                print(f"Processed sample {idx+1}/{len(samples)} for {name} | U: {u_score}, M: {m_score} | Checkpointed.")
            
    print(f"\nDone. Final results saved to {checkpoint_file}")

if __name__ == "__main__":
    run_evaluation()
