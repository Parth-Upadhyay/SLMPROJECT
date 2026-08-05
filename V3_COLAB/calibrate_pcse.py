"""
Reads all traces from results/traces/, computes the empirical
relationship between PRM scores and correctness, and outputs
calibrated thresholds for the ThresholdStateClassifier.
"""

import os
import json
import glob
import numpy as np

import os
import json
import glob
import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Calibrate PCSE threshold on a held-out calibration split.")
    parser.add_argument("--cal-split", type=int, default=100, help="Number of held-out samples for calibration (default: 100)")
    parser.add_argument("--traces-dir", type=str, default=None, help="Path to traces directory")
    parser.add_argument("--save-threshold", type=str, default=None, help="File to save the optimal threshold to")
    args = parser.parse_args()

    traces_dir = args.traces_dir or os.path.join(os.path.dirname(__file__), "..", "results", "traces")
    if not os.path.exists(traces_dir):
        print(f"Traces directory {traces_dir} not found.")
        return

    files = glob.glob(os.path.join(traces_dir, "*.json"))
    print(f"Found {len(files)} total traces.")

    cal_scores, cal_labels = [], []
    eval_scores, eval_labels = [], []
    
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            try:
                trace = json.load(f)
                is_correct = trace.get("is_correct", False)
                
                # Extract sample index from trace_id or filename
                trace_id = trace.get("trace_id", os.path.basename(fpath))
                try:
                    sample_idx = int(trace_id.rsplit("_", 1)[-1])
                except Exception:
                    sample_idx = 0

                prm_reward = None
                health_hist = trace.get("health_history", [])
                if health_hist:
                    prm_reward = health_hist[0].get("health_score")
                    
                if prm_reward is not None:
                    if sample_idx < args.cal_split:
                        cal_scores.append(prm_reward)
                        cal_labels.append(1 if is_correct else 0)
                    else:
                        eval_scores.append(prm_reward)
                        eval_labels.append(1 if is_correct else 0)
            except Exception:
                continue

    if not cal_scores:
        print("No valid calibration traces found. Using all available traces.")
        cal_scores, cal_labels = eval_scores, eval_labels
        eval_scores, eval_labels = [], []

    cal_scores = np.array(cal_scores)
    cal_labels = np.array(cal_labels)
    
    # Grid search on calibration split ONLY
    best_threshold = 0.5
    best_cal_acc = 0.0
    
    thresholds = np.linspace(0.0, 1.0, 101)
    for t in thresholds:
        preds = (cal_scores >= t).astype(int)
        accuracy = np.mean(preds == cal_labels)
        if accuracy > best_cal_acc:
            best_cal_acc = accuracy
            best_threshold = t

    print("\n=== PCSE CALIBRATION RESULTS (Held-Out Split) ===")
    print(f"Calibration split size: {len(cal_scores)} traces (indices < {args.cal_split})")
    print(f"Optimal reasoning_quality threshold: {best_threshold:.3f}")
    print(f"Calibration Set Accuracy at threshold: {best_cal_acc*100:.1f}%")

    if eval_scores:
        eval_scores = np.array(eval_scores)
        eval_labels = np.array(eval_labels)
        eval_preds = (eval_scores >= best_threshold).astype(int)
        eval_acc = np.mean(eval_preds == eval_labels)
        print(f"\nEvaluation Set Accuracy (Held-Out {len(eval_scores)} samples): {eval_acc*100:.1f}%")
        
        tp = np.sum((eval_preds == 1) & (eval_labels == 1))
        tn = np.sum((eval_preds == 0) & (eval_labels == 0))
        fp = np.sum((eval_preds == 1) & (eval_labels == 0))
        fn = np.sum((eval_preds == 0) & (eval_labels == 1))
        
        print("\nEvaluation Set Confusion Matrix:")
        print(f"True Positive: {tp}, True Negative: {tn}, False Positive: {fp}, False Negative: {fn}")
        
        all_scores = np.concatenate((cal_scores, eval_scores))
        all_labels = np.concatenate((cal_labels, eval_labels))
        all_preds = (all_scores >= best_threshold).astype(int)
        all_acc = np.mean(all_preds == all_labels)
        print(f"\nCombined Overall Accuracy ({len(all_scores)} samples): {all_acc*100:.1f}%")

    print("\nRecommended MATH_THRESHOLDS configuration:")
    print("MATH_THRESHOLDS = {")
    print(f"    'healthy_min_reasoning': {min(1.0, best_threshold + 0.1):.2f},")
    print(f"    'failure_max_quality': {max(0.0, best_threshold - 0.2):.2f},")
    print("    'healthy_max_repetition': 0.2,")
    print("    'drift_min_repetition': 0.4,")
    print("    'hallucination_min_uncertainty': 0.6,")
    print("    'failure_min_repetition': 0.6")
    print("}")

    if args.save_threshold:
        with open(args.save_threshold, "w", encoding="utf-8") as f:
            f.write(str(best_threshold))
        print(f"\nSaved best threshold ({best_threshold}) to {args.save_threshold}")

if __name__ == "__main__":
    main()
