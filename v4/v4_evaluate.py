import sys
import io

# Fix Windows unicode printing errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import json
import time
import numpy as np
import torch
from v4_solver import V4Solver
from pathlib import Path

def evaluate_v4(
    num_samples: int = 50,
    k: int = 6,
    seed: int = 42,
    test_name: str = "test"
):
    """Evaluate V4 with self-consistency and agreement-based health"""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING V4 (SELF-CONSISTENCY)")
    print(f"Samples: {num_samples} | k: {k} | seed: {seed}")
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
            "k": k,
            "seed": seed,
            "test_name": test_name,
            "metrics_used": ["agreement_rate"]
        },
        "results": [],
        "metrics": {}
    }
    
    correct = 0
    total_latency = 0.0
    all_latencies = []
    
    # Aggregate component scores for ablation
    all_components = {
        "agreement_rate": []
    }
    
    from tqdm import tqdm
    for i, sample in tqdm(enumerate(samples), total=num_samples, desc="Evaluating"):
        print(f"[{i+1:3d}/{num_samples}] {sample['question'][:60]}...", flush=True)
        
        import gc; gc.collect(); torch.cuda.empty_cache()
        torch.manual_seed(seed + i)
        
        try:
            result = solver.solve_self_consistent(
                question=sample["question"],
                k=k
            )
            
            is_correct = check_correctness(result["majority_answer"], sample["answer"])
            all_components["agreement_rate"].append(result["agreement_rate"])
            
            result_entry = {
                "sample_id": i,
                "question": sample["question"],
                "predicted_answer": result["majority_answer"],
                "ground_truth": sample["answer"],
                "correct": is_correct,
                "agreement_rate": float(result["agreement_rate"]),
                "k": result["k"],
                "boxed_answers": result["boxed_answers"],
                "latency_seconds": float(result["latency_seconds"])
            }
            results["results"].append(result_entry)
            
            # STORE RESULTS QUESTION WISE IN THE RESULTS SECTION
            trace_folder = Path("results") / "traces"
            trace_folder.mkdir(parents=True, exist_ok=True)
            trace_file = trace_folder / f"{test_name}_q{i}.json"
            with open(trace_file, "w", encoding="utf-8") as f:
                json.dump(result_entry, f, indent=2)
            
            if is_correct:
                correct += 1
                print(f"     ✓ CORRECT (Agreement: {result['agreement_rate']:.2f})")
            else:
                print(f"     ✗ WRONG (Agreement: {result['agreement_rate']:.2f})")
            
            all_latencies.append(result["latency_seconds"])
            total_latency += result["latency_seconds"]
        
        except Exception as e:
            print(f"     ✗ ERROR: {str(e)}")
            results["results"].append({
                "sample_id": i,
                "error": str(e)
            })
            
    # Compute metrics
    accuracy = (correct / num_samples) * 100
    avg_latency = float(np.mean(all_latencies)) if all_latencies else 0.0
    median_latency = float(np.median(all_latencies)) if all_latencies else 0.0
    p95_latency = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0
    p99_latency = float(np.percentile(all_latencies, 99)) if all_latencies else 0.0
    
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
        "total_latency_seconds": total_latency,
        "avg_latency_seconds": avg_latency,
        "median_latency_seconds": median_latency,
        "p95_latency_seconds": p95_latency,
        "p99_latency_seconds": p99_latency,
        "total_correct": correct,
        "total_samples": num_samples,
        "component_statistics": component_stats
    }
    
    # Save results
    subfolder = Path("slm_results")
    subfolder.mkdir(exist_ok=True)
    out_file = subfolder / f"{test_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"✓ Accuracy: {accuracy:.2f}% ({correct}/{num_samples})")
    print(f"✓ Questions Evaluated: {len(all_latencies)}")
    print(f"✓ Total Runtime: {total_latency:.2f}s")
    print(f"✓ Mean Latency: {avg_latency:.2f}s | Median: {median_latency:.2f}s")
    print(f"✓ P95 Latency: {p95_latency:.2f}s | P99: {p99_latency:.2f}s")
    print(f"\n✓ Component means:")
    for comp_name, stats in component_stats.items():
        print(f"  {comp_name}: {stats['mean']:.3f} (±{stats['std']:.3f})")
    print(f"{'='*60}\n")
    
    return results

from math_verify import parse, verify

def check_correctness(predicted: str, ground_truth: str) -> bool:
    import re

    def extract_boxed(text: str) -> str:
        # find LAST \boxed{...} allowing nested braces
        idx = text.rfind('\\boxed{')
        if idx == -1:
            return text.strip().split('\n')[-1].strip()
        depth = 0
        start = idx + len('\\boxed{')
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                if depth == 0:
                    return text[start:i]
                depth -= 1
        return text[start:]

    pred_str = extract_boxed(predicted)
    gt_str = ground_truth  # ground truth in math500_samples.json has no \boxed wrapper

    try:
        pred_parsed = parse(pred_str)
        gt_parsed = parse(gt_str)
        if verify(gt_parsed, pred_parsed):
            return True
    except Exception:
        pass

    # fallback: aggressive string normalization (old behavior, as safety net)
    def clean(s: str) -> str:
        s = s.lower()
        for tok in ['\\left', '\\right', '\\!', '\\,', '\\ ', '\\text{', '\\dfrac{',
                    '\\tfrac{', '\\cfrac{', '\\frac{', ' ', ',', '$']:
            s = s.replace(tok, '' if not tok.endswith('{') else '(')
        s = s.replace('}', ')')
        return s.strip()

    return clean(pred_str) == clean(gt_str) and bool(pred_str.strip())

if __name__ == "__main__":
    evaluate_v4(num_samples=100, k=6, seed=42, test_name="math500_eval_100q")
