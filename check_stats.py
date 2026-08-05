import os
import json
import glob

def get_stats(pattern, excludes=None):
    all_files = glob.glob(pattern)
    files = all_files
    if excludes:
        for ex in excludes:
            files = [f for f in files if ex not in f]
    
    correct = 0
    total = 0
    total_latency = 0.0
    
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
                if data.get("is_correct") is True:
                    correct += 1
                total += 1
                latency = data.get("total_latency_ms", 0)
                total_latency += latency
        except Exception:
            pass
            
    if total > 0:
        avg_latency_sec = (total_latency / total) / 1000.0
        accuracy = (correct / total) * 100
        return correct, total, accuracy, avg_latency_sec
        
    return 0, 0, 0.0, 0.0

stages = [
    ("Single SLM (Baseline)", "results/math500_rigorous/SINGLEMATH500/math500_Single_SLM_*.json", None),
    ("Phase 1: Council (No PCSE)", "results/math500_rigorous/traces/math500_Council_+_Checkpoints_+_Memory_+_PRM_+_Health_Monitor_*.json", ("+_PCSE",)),
    ("Phase 3a: Council + PCSE", "results/math500_rigorous/traces/math500_Council_+_Checkpoints_+_Memory_+_PRM_+_Health_Monitor_+_PCSE_*.json", ("+_Runtime_Verifier",)),
    ("Phase 3b: PCSE + Verifier + Controller", "results/math500_rigorous/traces/math500_Council_+_Checkpoints_+_Memory_+_PRM_+_Health_Monitor_+_PCSE_+_Runtime_Verifier_+_Controller_*.json", None),
    ("Phase 4: PCSE + Verifier (Retry Loop)", "results/math500_rigorous/traces/math500_Council_+_Checkpoints_+_Memory_+_PRM_+_Health_Monitor_+_PCSE_+_Runtime_Verifier_*.json", ("+_Controller", "+_PRM_Critique")),
    ("Phase 5: PCSE + Verifier + PRM Critique", "results/math500_rigorous/traces/math500_Council_+_Checkpoints_+_Memory_+_PRM_+_Health_Monitor_+_PCSE_+_Runtime_Verifier_+_PRM_Critique_*.json", None)
]

print(f"{'Architecture Stage':<40} | {'Correct':<8} | {'Total':<6} | {'Accuracy':<10} | {'Avg Time/Q'}")
print("-" * 90)

for name, pattern, exclude in stages:
    c, t, acc, avg_time = get_stats(pattern, exclude)
    if t > 0:
        print(f"{name:<40} | {c:<8} | {t:<6} | {acc:>6.2f}%   | {avg_time:>6.2f} sec")
    else:
        print(f"{name:<40} | {'0':<8} | {'0':<6} | {'N/A':>6}   | {'N/A':>9}")
