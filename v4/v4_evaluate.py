import json
import time
import numpy as np
from v4_solver import V4Solver
from pathlib import Path

def evaluate_v4(
    num_samples: int = 50,
    threshold: float = 0.5,
    test_name: str = "test"
):
    """Evaluate V4 with real PCSE metrics and DTMC chunking"""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING V4 (REAL PCSE METRICS & DTMC)")
    print(f"Samples: {num_samples}")
    print(f"Threshold: {threshold:.3f}")
    print(f"{'='*60}\n")
    
    solver = V4Solver()
    
    print(f"[Evaluate] Loading math500_samples.json...")
    try:
        with open("math500_samples.json") as f:
            all_samples = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: math500_samples.json not found!")
        raise
    
    if len(all_samples) < num_samples:
        num_samples = len(all_samples)
    
    samples = all_samples[:num_samples]
    print(f"[Evaluate] ✓ Loaded {len(samples)} samples\n")
    
    results = {
        "config": {
            "num_samples": num_samples,
            "threshold": threshold,
            "test_name": test_name,
            "metrics_used": ["prm", "repetition", "entropy", "confidence", "velocity", "consistency", "length_anomaly"]
        },
        "results": [],
        "metrics": {}
    }
    
    correct = 0
    total_latency = 0.0
    escalations = 0
    retry_helps = 0
    
    # Aggregate component scores for ablation
    all_components = {
        "prm": [], "repetition": [], "entropy": [], 
        "confidence": [], "velocity": [], "consistency": [], "length_anomaly": []
    }
    
    for i, sample in enumerate(samples):
        print(f"[{i+1:3d}/{num_samples}] {sample['question'][:60]}...")
        
        try:
            result = solver.solve_with_adaptive_verification(
                question=sample["question"],
                threshold=threshold
            )
            
            is_correct = check_correctness(result["answer"], sample["answer"])
            
            if "health_components" in result and result["health_components"]:
                for comp_name in all_components.keys():
                    if comp_name in result["health_components"]:
                        all_components[comp_name].append(result["health_components"][comp_name])
            
            results["results"].append({
                "sample_id": i,
                "question": sample["question"],
                "predicted_answer": result["answer"],
                "ground_truth": sample["answer"],
                "correct": is_correct,
                "health_score": float(result["health_score"]),
                "health_components": {k: float(v) for k, v in result.get("health_components", {}).items()},
                "dtmc_trajectory": result.get("dtmc_trajectory", []),
                "latency_seconds": float(result["latency_seconds"]),
                "escalated": result["escalated"],
                "retry_helped": result["retry_helped"]
            })
            
            if is_correct:
                correct += 1
                print(f"     ✓ CORRECT")
            else:
                print(f"     ✗ WRONG")
            
            total_latency += result["latency_seconds"]
            if result["escalated"]: escalations += 1
            if result["retry_helped"]: retry_helps += 1
        
        except Exception as e:
            print(f"     ✗ ERROR: {str(e)}")
            results["results"].append({
                "sample_id": i,
                "error": str(e)
            })
            
    # Compute metrics
    accuracy = (correct / num_samples) * 100
    avg_latency = total_latency / num_samples
    escalation_rate = (escalations / num_samples) * 100
    retry_success_rate = (retry_helps / escalations * 100) if escalations > 0 else 0.0
    
    component_stats = {}
    for comp_name, values in all_components.items():
        if values:
            component_stats[comp_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values))
            }
            
    results["metrics"] = {
        "accuracy_percent": accuracy,
        "avg_latency_seconds": avg_latency,
        "escalation_rate_percent": escalation_rate,
        "retry_success_rate_percent": retry_success_rate,
        "total_correct": correct,
        "total_samples": num_samples,
        "escalation_count": escalations,
        "retry_helps_count": retry_helps,
        "component_statistics": component_stats
    }
    
    # Save results
    Path("results").mkdir(exist_ok=True)
    out_file = f"results/{test_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"✓ Accuracy: {accuracy:.2f}% ({correct}/{num_samples})")
    print(f"✓ Latency: {avg_latency:.2f}s")
    print(f"✓ Escalation: {escalation_rate:.2f}% ({escalations} samples)")
    print(f"✓ Retry Success: {retry_success_rate:.2f}%")
    print(f"\n✓ Component means:")
    for comp_name, stats in component_stats.items():
        print(f"  {comp_name}: {stats['mean']:.3f} (±{stats['std']:.3f})")
    print(f"{'='*60}\n")
    
    return results

def check_correctness(predicted: str, ground_truth: str) -> bool:
    import re
    def extract_final_answer(text):
        match = re.search(r'\\boxed{([^}]+)}', text)
        if match: return match.group(1).strip()
        lines = text.strip().split('\n')
        return lines[-1].strip() if lines else ""
    
    pred_ans = extract_final_answer(predicted).lower()
    true_ans = extract_final_answer(ground_truth).lower()
    return pred_ans == true_ans

if __name__ == "__main__":
    evaluate_v4(num_samples=5, threshold=0.5, test_name="v4_real_pcse_test")
