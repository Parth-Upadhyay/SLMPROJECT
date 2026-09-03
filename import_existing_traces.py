"""
Import and normalize all existing traces and final results from results/ and slm_results/
into results_sprint/ so that the sprint runner skips everything already done.
"""
import json
import glob
import re
import shutil
from pathlib import Path

RESULTS_SPRINT = Path("results_sprint")
MATH500_TRACES = RESULTS_SPRINT / "math500" / "traces"
MATH500_TRACES.mkdir(parents=True, exist_ok=True)

def import_all():
    print("Importing existing MATH-500 traces...")
    
    # 1. Baseline phi4_mini (383 traces from results/traces/baseline_phi4_mini/q000.json -> phi4_mini_latest_k1_q0.json)
    base_traces = glob.glob("results/traces/baseline_phi4_mini/q*.json")
    print(f"  Found {len(base_traces)} baseline phi4 traces in results/traces/baseline_phi4_mini/")
    for fp in base_traces:
        m = re.search(r"q(\d+)\.json", fp)
        if m:
            qid = int(m.group(1))
            dest = MATH500_TRACES / f"phi4_mini_latest_k1_q{qid}.json"
            if not dest.exists():
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data["dataset"] = "math500"
                data["solver"] = "phi4-mini:latest"
                data["k_max"] = 1
                data.setdefault("agreement_rate", 1.0)
                data.setdefault("confidence_tier", "BASELINE")
                with open(dest, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)

    # 2. v4 k3 (500 traces) -> phi4_mini_latest_k3
    v4_k3 = glob.glob("results/traces/v4_k3_prm_off_q*.json")
    print(f"  Found {len(v4_k3)} v4 k3 traces")
    for fp in v4_k3:
        m = re.search(r"q(\d+)\.json", fp)
        if m:
            qid = int(m.group(1))
            dest = MATH500_TRACES / f"phi4_mini_latest_k3_q{qid}.json"
            if not dest.exists():
                shutil.copyfile(fp, dest)

    # 3. v4 k5 (500 traces) -> phi4_mini_latest_k5
    v4_k5 = glob.glob("results/traces/v4_k5_prm_off_q*.json")
    print(f"  Found {len(v4_k5)} v4 k5 traces")
    for fp in v4_k5:
        m = re.search(r"q(\d+)\.json", fp)
        if m:
            qid = int(m.group(1))
            dest = MATH500_TRACES / f"phi4_mini_latest_k5_q{qid}.json"
            if not dest.exists():
                shutil.copyfile(fp, dest)

    # 4. phi3_small k3 (500 traces) -> phi3_5_latest_k3
    phi3_k3 = glob.glob("results/traces/phi3_small_k3_q*.json")
    print(f"  Found {len(phi3_k3)} phi3_small k3 traces")
    for fp in phi3_k3:
        m = re.search(r"q(\d+)\.json", fp)
        if m:
            qid = int(m.group(1))
            dest = MATH500_TRACES / f"phi3_5_latest_k3_q{qid}.json"
            if not dest.exists():
                shutil.copyfile(fp, dest)

    # 5. phi3_small k5 (128 traces) -> phi3_5_latest_k5
    phi3_k5 = glob.glob("results/traces/phi3_small_k5_q*.json")
    print(f"  Found {len(phi3_k5)} phi3_small k5 traces")
    for fp in phi3_k5:
        m = re.search(r"q(\d+)\.json", fp)
        if m:
            qid = int(m.group(1))
            dest = MATH500_TRACES / f"phi3_5_latest_k5_q{qid}.json"
            if not dest.exists():
                shutil.copyfile(fp, dest)

    # 6. Check slm_results/ for full final JSONs to place in results_sprint/math500/
    slm_dir = Path("slm_results")
    mapping = {
        "phi3_small_k3.json": "phi3_5_latest_k3_final.json",
        "v4_k3_prm_off.json": "phi4_mini_latest_k3_final.json",
        "v4_k5_prm_off.json": "phi4_mini_latest_k5_final.json",
    }
    for src_name, dst_name in mapping.items():
        src = slm_dir / src_name
        dst = RESULTS_SPRINT / "math500" / dst_name
        if src.exists() and not dst.exists():
            with open(src, "r", encoding="utf-8") as f:
                data = json.load(f)
            data.setdefault("config", {})
            data["config"]["dataset"] = "math500"
            with open(dst, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"  Copied {src} -> {dst}")

    print("Import completed successfully!")

if __name__ == "__main__":
    import_all()
