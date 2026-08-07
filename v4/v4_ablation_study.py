import json
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def load_evaluation_results(filepath: str = "results/math500_eval.json"):
    if not os.path.exists(filepath):
        print(f"Error: Could not find {filepath}.")
        print("Please run `python v4_evaluate.py` first to generate the dataset!")
        return None
    with open(filepath, "r") as f:
        return json.load(f)

def run_ablation_study(results_file="results/math500_eval.json"):
    print("="*60)
    print("PHASE 2: PCSE ABLATION STUDY & STATISTICAL BASELINES")
    print("="*60)
    
    data = load_evaluation_results(results_file)
    if not data: return
    
    samples = data["results"]
    print(f"Loaded {len(samples)} trajectories.\n")
    
    y_true = []       # 1 if the model got it WRONG (failure), 0 if correct
    
    # Baseline 1: PRM-only predictions
    y_pred_prm = []
    
    # Baseline 2: Moving Average Smoothing predictions
    y_pred_ema = []
    
    # PCSE (Proposed) predictions
    y_pred_pcse = []
    
    # For Logistic Regression (Baseline 3)
    X_features = []
    
    for s in samples:
        is_failure = 1 if not s["correct"] else 0
        y_true.append(is_failure)
        
        # 1. PRM Only Baseline
        # Predict failure if PRM score < 0.5
        prm_score = s.get("health_components", {}).get("prm", 0.5)
        y_pred_prm.append(1 if prm_score < 0.5 else 0)
        
        # 2. Moving Average Baseline (EMA)
        # Apply EMA to the trajectory chunks
        traj = s.get("dtmc_trajectory", [])
        if not traj:
            y_pred_ema.append(1 if s.get("health_score", 1.0) < 0.75 else 0)
        else:
            ema_val = traj[0].get("health", 0.5)
            alpha = 0.2
            for step in traj[1:]:
                ema_val = (alpha * step.get("health", 0.5)) + ((1 - alpha) * ema_val)
            y_pred_ema.append(1 if ema_val < 0.75 else 0)
            
        # 3. Logistic Regression Baseline (Extracting feature vector)
        if traj:
            X_features.append([traj[-1].get("health", 0.5), prm_score, len(traj)])
        else:
            X_features.append([s.get("health_score", 0.5), prm_score, 1])
            
        # 4. PCSE Proposed
        # The DTMC already aborted or predicted failure if escalated == True
        y_pred_pcse.append(1 if s.get("escalated", False) else 0)

    # Train Baseline 3 (Logistic Regression) on the dataset
    clf = LogisticRegression(class_weight='balanced')
    X = np.array(X_features)
    y = np.array(y_true)
    
    try:
        clf.fit(X, y)
        y_pred_lr = clf.predict(X)
    except:
        y_pred_lr = [0]*len(y)
        
    baselines = {
        "Baseline 1: PRM-Only (LLM-as-Judge)": y_pred_prm,
        "Baseline 2: Moving Average Smoothing": y_pred_ema,
        "Baseline 3: Logistic Regression (HMM Approx)": y_pred_lr,
        "Proposed: PCSE Micro-Level DTMC": y_pred_pcse
    }
    
    print(f"{'Method':<45} | {'Acc':<6} | {'Precision':<9} | {'Recall':<6} | {'F1':<5}")
    print("-" * 80)
    
    best_f1 = 0
    best_method = ""
    
    for name, y_pred in baselines.items():
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        
        print(f"{name:<45} | {acc:.3f} | {precision:.3f}     | {recall:.3f}  | {f1:.3f}")
        
        if f1 > best_f1 and "Proposed" not in name:
            best_f1 = f1
            best_method = name
            
    print("-" * 80)
    
if __name__ == "__main__":
    import sys
    results_file = sys.argv[1] if len(sys.argv) > 1 else "results/test.json"
    run_ablation_study(results_file)
