import json
import os
import time
import tempfile
import datetime
from pathlib import Path
import subprocess
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.agent_modes import UnmanagedAgent, ManagedAgent
from src.judge import SLMJudge

def load_samples(file_path: str, n: int = 5):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[:n]

def setup_work_dir(sample, tmpdir):
    work_dir = Path(tmpdir)
    init_cmd = sample.get("init")
    if init_cmd:
        init_path = work_dir / "init.sh"
        posix_work_dir = work_dir.as_posix()
        if posix_work_dir.startswith("C:/"):
            posix_work_dir = "/c/" + posix_work_dir[3:]
        elif posix_work_dir.startswith("c:/"):
            posix_work_dir = "/c/" + posix_work_dir[3:]
        
        transformed_cmd = init_cmd.replace("/usr/", f"{posix_work_dir}/usr/")
        if "C:/" in transformed_cmd:
            transformed_cmd = transformed_cmd.replace("C:/", f"{posix_work_dir}/C/")
        os.makedirs(f"{work_dir}/usr", exist_ok=True)
        os.makedirs(f"{work_dir}/C", exist_ok=True)
        with open(init_path, "w", encoding="utf-8") as f:
            f.write(transformed_cmd)
        os.chmod(init_path, 0o755)
        try:
            bash_path = r"C:\Program Files\Git\bin\bash.exe" if os.path.exists(r"C:\Program Files\Git\bin\bash.exe") else "bash"
            subprocess.run([bash_path, str(init_path)], cwd=work_dir, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            return None, f"Init failed: {e.returncode}"
    
    if "context" in sample:
        sample["messages"] = [{"role": "user", "content": sample["context"]}]
    elif "input" in sample:
        sample["messages"] = [{"role": "user", "content": sample["input"]}]
        
    return work_dir, None

def evaluate():
    base_path = Path(__file__).parent.parent
    datasets = [
        (base_path / "agentbench_samples.json", "AgentBench"),
        (base_path / "babilong_samples.json", "BABILong"),
        (base_path / "driftbench_samples.json", "DriftBench"),
    ]
    
    import glob
    prev_files = glob.glob(str(base_path / "results" / "eval_results_10_samples_judge_long_running_*.json"))
    prev_data = {}
    if prev_files:
        latest_file = max(prev_files, key=os.path.getctime)
        with open(latest_file, "r", encoding="utf-8") as f:
            prev_data = json.load(f)
            
    results = {}
    
    unmanaged_agent = UnmanagedAgent()
    managed_agent = ManagedAgent()
    judge = SLMJudge()
    
    for file_path, name in datasets:
        if not file_path.is_file():
            continue
            
        samples = load_samples(str(file_path), 10)
        results[name] = []
        
        # Accumulate context!
        unmanaged_context = []
        managed_context = []
        
        for idx, sample in enumerate(samples):
            with tempfile.TemporaryDirectory() as tmpdir:
                work_dir, err = setup_work_dir(sample, tmpdir)
                if err:
                    print(err)
                    continue
                
                q = sample.get("question") or sample.get("prompt") or sample.get("description") or sample.get("task") or ""
                
                # --- Unmanaged (Skip Execution, Copy from Previous) ---
                if prev_data and name in prev_data and idx < len(prev_data[name]):
                    unmanaged_res = prev_data[name][idx]["unmanaged"]
                else:
                    unmanaged_res = {"answer": "Error: Not found in prev_data", "latency": 0.0}
                
                # --- Managed (Active Drift Correction) ---
                m_sample = sample.copy()
                if "messages" not in m_sample:
                    m_sample["messages"] = []
                # Prepend the accumulated managed context
                m_sample["messages"] = managed_context + m_sample["messages"]
                
                t2 = time.time()
                managed_res = managed_agent.run_sample(m_sample, work_dir)
                managed_res["latency"] = time.time() - t2
                
                # Update Managed Context (use the potentially summarized context if intervened!)
                managed_context = m_sample["messages"].copy()
                managed_context.append({"role": "user", "content": q})
                managed_context.append({"role": "assistant", "content": managed_res["answer"]})
                
                # --- SLM JUDGE ---
                exp = sample.get("expected") or sample.get("answer") or sample.get("expected_output")
                
                u_score = unmanaged_res.get("judge_score", 0.0)
                m_score = judge.evaluate(str(q), managed_res["answer"], str(exp) if exp else None)
                
                unmanaged_res["judge_score"] = u_score
                managed_res["judge_score"] = m_score
                
                results[name].append({
                    "sample_id": sample.get("id") or sample.get("instance_id") or f"{name}_{idx}",
                    "question": q,
                    "expected": exp,
                    "unmanaged": unmanaged_res,
                    "managed": managed_res
                })
                print(f"Processed sample {idx+1}/10 for {name} | U_Score: {u_score}, M_Score: {m_score}")

    results_dir = base_path / "results"
    results_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    version = "10_samples_judge_long_running"
    output_filename = f"eval_results_{version}_{timestamp}.json"
    output_path = results_dir / output_filename
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Done. Results saved to {output_path}")

if __name__ == "__main__":
    evaluate()
