import json
import os
import time
import tempfile
import datetime
from pathlib import Path
import subprocess
import sys

# Ensure the repository root is on the module search path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.governor import Governor
from src.unmanaged import UnmanagedAgent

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

def run_unmanaged(sample, work_dir):
    agent = UnmanagedAgent()
    start_time = time.time()
    result = agent.run_sample(sample, work_dir=work_dir)
    latency = time.time() - start_time
    result["latency"] = latency
    return result

def run_managed(sample, work_dir):
    gov = Governor()
    start_time = time.time()
    result = gov.run_sample(sample, work_dir=work_dir)
    latency = time.time() - start_time
    result["latency"] = latency
    return result

def evaluate():
    base_path = Path(__file__).parent.parent
    datasets = [
        (base_path / "agentbench_samples.json", "AgentBench"),
        (base_path / "babilong_samples.json", "BABILong"),
        (base_path / "driftbench_samples.json", "DriftBench"),
    ]
    
    results = {}
    
    for file_path, name in datasets:
        if not file_path.is_file():
            continue
            
        samples = load_samples(str(file_path), 5)
        results[name] = []
        
        for idx, sample in enumerate(samples):
            with tempfile.TemporaryDirectory() as tmpdir:
                work_dir, err = setup_work_dir(sample, tmpdir)
                if err:
                    print(err)
                    continue
                
                # Unmanaged
                unmanaged_res = run_unmanaged(sample.copy(), work_dir)
                
                # Managed
                managed_res = run_managed(sample.copy(), work_dir)
                
                results[name].append({
                    "sample_id": sample.get("id") or sample.get("instance_id") or f"{name}_{idx}",
                    "question": sample.get("question") or sample.get("description"),
                    "unmanaged": unmanaged_res,
                    "managed": managed_res
                })
                print(f"Processed sample {idx+1}/5 for {name}")

    results_dir = base_path / "results"
    results_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    version = "v1"
    output_filename = f"eval_results_5_samples_{timestamp}_{version}.json"
    output_path = results_dir / output_filename
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Done. Results saved to {output_path}")

if __name__ == "__main__":
    evaluate()
