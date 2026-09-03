import sys
from pathlib import Path

# Add parent directory to path to import v4 modules if needed
sys.path.append(str(Path(__file__).parent))

from v4_evaluate import evaluate_v4

def run_experiments():
    print("============================================================")
    print("RUNNING ADAPTIVE SELF-CONSISTENCY EXPERIMENTS")
    print("============================================================")
    
    # Using a large number to evaluate all available samples
    num_samples = 500 
    
    runs = [
        {"test_name": "v4_k1_prm_off", "k_max": 1, "prm_mode": "off"},
        {"test_name": "v4_k3_prm_off", "k_max": 3, "prm_mode": "off"},
        {"test_name": "v4_k5_prm_off", "k_max": 5, "prm_mode": "off"},
    ]
    
    for run in runs:
        print(f"\n\n>>> STARTING RUN: {run['test_name']} (k_max={run['k_max']}, prm_mode={run['prm_mode']})")
        evaluate_v4(
            num_samples=num_samples,
            k_max=run['k_max'],
            prm_mode=run['prm_mode'],
            seed=42,
            test_name=run['test_name']
        )
        print(f"<<< FINISHED RUN: {run['test_name']}")

if __name__ == "__main__":
    run_experiments()
