"""
Reads all traces from results/traces/, computes the empirical
relationship between PRM scores and correctness, and outputs
calibrated thresholds for the ThresholdStateClassifier.
"""

import os
import json
import glob
import numpy as np

def main():
    traces_dir = os.path.join(os.path.dirname(__file__), "..", "results", "traces")
    if not os.path.exists(traces_dir):
        print(f"Traces directory {traces_dir} not found.")
        return

    files = glob.glob(os.path.join(traces_dir, "*.json"))
    print(f"Found {len(files)} traces for calibration.")

    scores = []
    labels = []
    
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            try:
                trace = json.load(f)
                is_correct = trace.get("is_correct", False)
                
                prm_reward = None
                
                # extract health_score which corresponds to reasoning_quality
                health_hist = trace.get("health_history", [])
                if health_hist:
                    prm_reward = health_hist[0].get("health_score")
                    
                if prm_reward is not None:
                    scores.append(prm_reward)
                    labels.append(1 if is_correct else 0)
            except Exception as e:
                continue

    if not scores:
        print("No traces with PRM/health scores found.")
        return

    scores = np.array(scores)
    labels = np.array(labels)
    
    # Simple grid search for optimal threshold
    best_threshold = 0.5
    best_accuracy = 0.0
    
    thresholds = np.linspace(0.0, 1.0, 101)
    for t in thresholds:
        preds = (scores >= t).astype(int)
        accuracy = np.mean(preds == labels)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = t

    print("\n=== PCSE CALIBRATION RESULTS ===")
    print(f"Analyzed {len(scores)} valid traces.")
    print(f"Optimal reasoning_quality threshold: {best_threshold:.3f}")
    print(f"Max Accuracy at threshold: {best_accuracy*100:.1f}%")
    
    preds = (scores >= best_threshold).astype(int)
    tp = np.sum((preds == 1) & (labels == 1))
    tn = np.sum((preds == 0) & (labels == 0))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    
    print("\nConfusion Matrix at optimal threshold:")
    print(f"True Positive: {tp}")
    print(f"True Negative: {tn}")
    print(f"False Positive: {fp}")
    print(f"False Negative: {fn}")
    
    print("\nRecommended MATH_THRESHOLDS configuration:")
    print("MATH_THRESHOLDS = {")
    print(f"    'healthy_min_reasoning': {min(1.0, best_threshold + 0.1):.2f},")
    print(f"    'failure_max_quality': {max(0.0, best_threshold - 0.2):.2f},")
    print("    'healthy_max_repetition': 0.2,")
    print("    'drift_min_repetition': 0.4,")
    print("    'hallucination_min_uncertainty': 0.6,")
    print("    'failure_min_repetition': 0.6")
    print("}")
    
    print("\nRecommended failure_probability_threshold: 0.25 (User configured)")

if __name__ == "__main__":
    main()
