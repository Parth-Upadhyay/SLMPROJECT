"""
Multi-model × multi-dataset sprint runner.
Models: phi4-mini, phi3.5, mistral:7b
Datasets: MATH-500, GSM8K, GPQA
k-values: 3, 5

Results layout:
  results_sprint/
    math500/
      phi4_mini_k3_final.json
      phi4_mini_k5_final.json
      phi3_5_latest_k3_final.json
      ...
      traces/
        phi4_mini_k3_q0.json ...
    gsm8k/
      ...
    gpqa/
      ...
    all_results_master.json   <- flat aggregate for analysis scripts
"""
import sys, io
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import json
import time
from pathlib import Path
from datetime import datetime
from dataset_evaluate import evaluate_dataset

# ============================================================
# CONFIGURATION
# ============================================================
MODELS = [
    {
        "name": "phi4-mini:latest",
        "key": "phi4_mini",
        "description": "Phi-4-mini 3.8B (Baseline)",
    },
    {
        "name": "phi3.5:latest",
        "key": "phi3_small",
        "description": "Phi-3.5-mini (Alternative 3.8B)",
    },
    {
        "name": "llama3.2",
        "key": "llama3_2",
        "description": "Llama 3.2 3B (Meta)",
    },
]

DATASETS = [
    {
        "name": "math500",
        "samples_file": "math500_samples.json",
        "num_samples": 500,
        "description": "MATH-500: Competition math benchmark",
    },
    {
        "name": "gsm8k",
        "samples_file": "gsm8k_samples.json",
        "num_samples": 500,  # GSM8K has 1319 test, use 500
        "description": "GSM8K: Grade school math word problems",
    },
    {
        "name": "gpqa",
        "samples_file": "gpqa_samples.json",
        "num_samples": 198,  # GPQA Diamond / MMLU STEM subset
        "description": "GPQA / MMLU STEM: Graduate-level science QA",
    },
]

# Evaluation modes: k=1 is Baseline (single-pass greedy), k=3 and k=5 are Self-Consistency
K_VALUES = [1, 3, 5]
K_LABELS = {
    1: "Baseline (k=1)",
    3: "Self-Consistency (k=3)",
    5: "Self-Consistency (k=5)",
}
SEED = 42
RESULTS_DIR = Path("results_sprint")
RESULTS_DIR.mkdir(exist_ok=True)
SLM_RESULTS_DIR = Path("slm_results")


def find_existing_result_for_dataset(dataset_name, model_key, k_val, model_name):
    """Check if a completed result already exists for this (dataset, model, k)."""
    dataset_dir = RESULTS_DIR / dataset_name

    model_id = (model_name
                .replace(":", "_").replace(".", "_")
                .replace("-", "_").replace("/", "_"))
    
    expected_samples = DATASETS[[d["name"] for d in DATASETS].index(dataset_name)]["num_samples"]

    # Candidate file locations to check
    candidate_paths = [
        dataset_dir / f"{model_id}_k{k_val}_final.json",
        dataset_dir / f"{model_key}_k{k_val}_final.json",
    ]

    # Model specific legacy names for MATH-500
    if dataset_name == "math500":
        candidate_paths.append(RESULTS_DIR / f"{model_id}_k{k_val}_final.json")
        candidate_paths.append(RESULTS_DIR / f"{model_key}_k{k_val}_final.json")
        if "phi4" in model_key:
            k_map = {3: "v4_k3_prm_off.json", 5: "v4_k5_prm_off.json"}
            if k_val in k_map:
                candidate_paths.append(SLM_RESULTS_DIR / k_map[k_val])
        elif "phi3" in model_key:
            candidate_paths.append(SLM_RESULTS_DIR / f"phi3_small_k{k_val}.json")
            candidate_paths.append(SLM_RESULTS_DIR / f"phi3_5_latest_k{k_val}.json")

    target = dataset_dir / f"{model_id}_k{k_val}_final.json"

    for cand in candidate_paths:
        if cand.exists():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if ("metrics" in data and "results" in data
                        and len(data["results"]) >= expected_samples * 0.95):
                    # Ensure normalized config and copy to canonical target path if needed
                    dataset_dir.mkdir(parents=True, exist_ok=True)
                    data.setdefault("config", {})
                    data["config"]["dataset"] = dataset_name
                    data["config"]["solver"] = model_name
                    data["config"]["k_max"] = k_val
                    if cand != target:
                        with open(target, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2)
                    return cand, data
            except Exception:
                pass

    return None, None



def run_experiment(dataset_cfg, model_cfg, k_val):
    """Run or reuse one (dataset × model × k) experiment."""
    dataset_name = dataset_cfg["name"]
    model_name = model_cfg["name"]
    model_key = model_cfg["key"]
    samples_file = dataset_cfg["samples_file"]
    num_samples = dataset_cfg["num_samples"]

    # 1. Check if dataset samples file exists
    if not Path(samples_file).exists():
        print(f"\n[SKIP] {dataset_name}: samples file '{samples_file}' not found. "
              f"Run: python download_datasets.py --datasets {dataset_name}")
        return None, "missing_data"

    # 2. Check for existing completed result
    existing_path, existing_data = find_existing_result_for_dataset(
        dataset_name, model_key, k_val, model_name)
    if existing_data is not None:
        print(f"\n[REUSE] {dataset_name.upper()} | {model_key} k={k_val} "
              f"| {existing_data['metrics']['accuracy_percent']:.1f}% | Source: {existing_path}")
        return existing_data, "reused"

    # 3. Run fresh evaluation
    print(f"\n[RUN] {dataset_name.upper()} | {model_key} k={k_val} | Started: {datetime.now().strftime('%H:%M:%S')}")
    try:
        result = evaluate_dataset(
            dataset=dataset_name,
            samples_file=samples_file,
            solver_name=model_name,
            num_samples=num_samples,
            k_max=k_val,
            seed=SEED,
            results_base_dir=str(RESULTS_DIR),
        )
        return result, "completed"
    except Exception as e:
        print(f"\n[FAILED] {dataset_name} | {model_key} k={k_val} | Error: {e}")
        return None, "failed"


def build_master_results(all_results):
    """Flatten experiment results into the all_results_master.json format the analysis script expects."""
    master = {}
    for (dataset, model_key, k_val), (data, _status) in all_results.items():
        if data is None:
            continue
        flat_key = f"{dataset}__{model_key}_k{k_val}"
        master[flat_key] = data
        # Also add legacy key format for backward compat with analysis script
        legacy_key = f"{model_key}_k{k_val}"
        if dataset == "math500":
            master[legacy_key] = data
    return master


def main():
    print("\n" + "=" * 70)
    print("MULTI-MODEL × MULTI-DATASET SPRINT")
    print("=" * 70)
    for d in DATASETS:
        print(f"  Dataset: {d['name']:10s} | {d['description']}")
    for m in MODELS:
        print(f"  Model:   {m['key']:12s} | {m['description']}")
    print(f"  k-values: {K_VALUES}")
    total = len(DATASETS) * len(MODELS) * len(K_VALUES)
    print(f"  Total experiments: {total}")
    print("=" * 70)

    all_results = {}
    stats = {"completed": 0, "reused": 0, "skipped": 0, "failed": 0}
    start_time = time.time()

    for dataset_cfg in DATASETS:
        for model_cfg in MODELS:
            for k_val in K_VALUES:
                data, status = run_experiment(dataset_cfg, model_cfg, k_val)
                key = (dataset_cfg["name"], model_cfg["key"], k_val)
                all_results[key] = (data, status)
                if status == "missing_data":
                    stats["skipped"] += 1
                elif status == "failed":
                    stats["failed"] += 1
                elif status == "reused":
                    stats["reused"] += 1
                else:
                    stats["completed"] += 1

    # Save master results
    master = build_master_results(all_results)
    master_file = RESULTS_DIR / "all_results_master.json"
    with open(master_file, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("SPRINT COMPLETE")
    print(f"  Completed:  {stats['completed']}")
    print(f"  Reused:     {stats['reused']}")
    print(f"  Skipped:    {stats['skipped']}  (missing dataset files)")
    print(f"  Failed:     {stats['failed']}")
    print(f"  Total time: {elapsed/3600:.2f}h")
    print(f"  Master results: {master_file}")
    print("=" * 70)
    return stats["failed"] == 0


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
