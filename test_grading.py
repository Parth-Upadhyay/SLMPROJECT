import os
import json
from pathlib import Path
from v4_evaluate import check_correctness

def main():
    trace_dir = Path("results/traces")
    if not trace_dir.exists():
        print("Trace directory not found!")
        return

    print(f"{'Trace File':<30} | {'Old Correct':<12} | {'New Correct':<12} | {'Changed?':<8}")
    print("-" * 70)

    recovered = 0
    total = 0

    for file_path in trace_dir.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        old_correct = data.get("correct", False)
        predicted = data.get("predicted_answer", "")
        ground_truth = data.get("ground_truth", "")
        
        new_correct = check_correctness(predicted, ground_truth)
        
        changed = old_correct != new_correct
        if not old_correct and new_correct:
            recovered += 1

        print(f"{file_path.name:<30} | {str(old_correct):<12} | {str(new_correct):<12} | {str(changed):<8}")
        total += 1
        
    print("-" * 70)
    print(f"Total traces: {total}")
    print(f"Points recovered: {recovered}")

if __name__ == "__main__":
    main()
