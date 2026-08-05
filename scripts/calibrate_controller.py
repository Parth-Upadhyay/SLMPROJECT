import os
import json
import glob
import numpy as np

def calibrate_controller_threshold():
    traces_dir = os.path.join(os.path.dirname(__file__), "..", "results", "traces")
    files = glob.glob(os.path.join(traces_dir, "*.json"))
    
    probs = []
    labels = []
    
    # We use all traces that have state_history to calibrate the Controller
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fp:
                t = json.load(fp)
                sh = t.get("state_history", [])
                if sh:
                    # Max failure probability during the generation
                    max_fp = max([state.get("failure_probability", 0.0) for state in sh])
                    probs.append(max_fp)
                    labels.append(1 if t.get("is_correct") else 0)
        except Exception:
            pass

    if not probs:
        print("No traces with PCSE state_history found for calibration.")
        return

    probs = np.array(probs)
    labels = np.array(labels) # 1 = Correct (Healthy), 0 = Incorrect (Should intervene)
    
    # We want to intervene (route) when failure_prob >= threshold.
    # A successful intervention catches an Incorrect answer (True Positive).
    # A false intervention wastes compute on a Correct answer (False Positive).
    
    best_f1 = 0
    best_thresh = 0.5
    print("=== Controller Calibration: Failure Threshold ===")
    
    for thresh in np.linspace(0.0, 1.0, 101):
        # Predict 1 (intervene) if prob >= thresh
        intervene = (probs >= thresh)
        
        tp = np.sum(intervene & (labels == 0)) # Caught a failure
        fp = np.sum(intervene & (labels == 1)) # Wasted compute on a success
        fn = np.sum((~intervene) & (labels == 0)) # Missed a failure (Single SLM fails)
        tn = np.sum((~intervene) & (labels == 1)) # Safely trusted Single SLM
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    print(f"Total traces analyzed: {len(probs)}")
    print(f"Optimal failure_probability_threshold: {best_thresh:.2f}")
    print(f"Expected F1 Score for interventions: {best_f1:.2f}")
    
    intervene = (probs >= best_thresh)
    tp = np.sum(intervene & (labels == 0))
    fp = np.sum(intervene & (labels == 1))
    fn = np.sum((~intervene) & (labels == 0))
    tn = np.sum((~intervene) & (labels == 1))
    
    print(f"At threshold {best_thresh:.2f}:")
    print(f"  - Caught Failures (Escalated to Council): {tp} / {np.sum(labels == 0)}")
    print(f"  - Wasted Compute (False Escalations): {fp} / {np.sum(labels == 1)}")
    print(f"  - Trusted Single SLM Correctly: {tn}")
    print(f"  - Single SLM Failures Missed: {fn}")
    
    print("\nRecommended fix in V3/controller.py:")
    print(f"failure_threshold: float = {best_thresh:.2f}")

if __name__ == '__main__':
    calibrate_controller_threshold()
