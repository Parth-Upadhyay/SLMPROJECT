import json
import os
import tempfile
from pathlib import Path

import sys
import os
# Ensure the repository root is on the module search path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from src.governor import Governor

# Helper to load first N samples from a JSON file
def load_samples(file_path: str, n: int = 2):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Assume the JSON is a list of sample dicts
    return data[:n]

def run_samples(sample_file: str, dataset_name: str, n: int = 2):
    samples = load_samples(sample_file, n)
    gov = Governor()
    results = []
    for idx, sample in enumerate(samples, start=1):
        # Create a temporary work directory for this sample
        with tempfile.TemporaryDirectory() as tmpdir:
            work_dir = Path(tmpdir)
            # If the sample provides an 'init' script, execute it in the work_dir
            init_cmd = sample.get("init")
            if init_cmd:
                # Write the init script to a file and run it
                init_path = work_dir / "init.sh"
                posix_work_dir = work_dir.as_posix()
                if posix_work_dir.startswith("C:/"):
                    posix_work_dir = "/c/" + posix_work_dir[3:]
                elif posix_work_dir.startswith("c:/"):
                    posix_work_dir = "/c/" + posix_work_dir[3:]
                
                # Transform absolute paths in init_cmd to relative inside work_dir
                # Replace occurrences of /usr/ with work_dir / "usr/"
                transformed_cmd = init_cmd.replace("/usr/", f"{posix_work_dir}/usr/")
                # For Windows style absolute paths (C:/...), replace with work_dir / "C/"
                if "C:/" in transformed_cmd:
                    transformed_cmd = transformed_cmd.replace("C:/", f"{posix_work_dir}/C/")
                # Ensure target directories exist before script runs
                os.makedirs(f"{work_dir}/usr", exist_ok=True)
                os.makedirs(f"{work_dir}/C", exist_ok=True)
                with open(init_path, "w", encoding="utf-8") as f:
                    f.write(transformed_cmd)
                os.chmod(init_path, 0o755)
                # Execute the init script and capture result
                import subprocess
                try:
                    bash_path = r"C:\Program Files\Git\bin\bash.exe" if os.path.exists(r"C:\Program Files\Git\bin\bash.exe") else "bash"
                    result = subprocess.run([bash_path, str(init_path)], cwd=work_dir, check=True, capture_output=True, text=True)
                except subprocess.CalledProcessError as e:
                    # Log the failure and skip this sample
                    print(f"Init script failed for sample {idx} of {dataset_name}: exit code {e.returncode}\nstdout: {e.stdout}\nstderr: {e.stderr}")
                    results.append({
                        "sample_id": sample.get("id"),
                        "dataset": dataset_name,
                        "error": f"Init script failed with exit code {e.returncode}",
                        "stdout": e.stdout,
                        "stderr": e.stderr,
                    })
                    continue
            # For BABILong samples, the benchmark provides a "context" or "input" field that should be passed as messages
            if "context" in sample:
                sample["messages"] = [{"role": "user", "content": sample["context"]}]
            elif "input" in sample:
                sample["messages"] = [{"role": "user", "content": sample["input"]}]
            # Run the governor on the sample
            result = gov.run_sample(sample, work_dir=work_dir)
            results.append(result)
    return results

if __name__ == "__main__":
    base_path = Path(__file__).parent.parent  # repo root
    datasets = [
        (base_path / "agentbench_samples.json", "AgentBench"),
        (base_path / "babilong_samples.json", "BABILong"),
        (base_path / "driftbench_samples.json", "DriftBench"),
    ]
    all_results = []
    for file_path, name in datasets:
        if file_path.is_file():
            res = run_samples(str(file_path), name, n=2)
            all_results.extend(res)
            print(f"--- {name} ({len(res)} samples) ---")
            for r in res:
                print(json.dumps(r, indent=2))
        else:
            print(f"Dataset file not found: {file_path}")
