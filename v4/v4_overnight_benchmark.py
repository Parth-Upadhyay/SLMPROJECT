import sys
import io
import json
import time
from pathlib import Path
import numpy as np

# Fix Windows unicode printing errors
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
except Exception:
    pass

from v4_solver import V4Solver
from v4_evaluate import check_correctness

def run_overnight_benchmark(num_samples: int = 500, k_v4: int = 3, seed: int = 42):
    print("=" * 70)
    print("      V4 OVERNIGHT BENCHMARK: BASELINE (k=1) vs FINAL V4 ARCH (k=3)")
    print(f"      Total Samples: {num_samples} | Model: phi4-mini:latest (Ollama)")
    print("=" * 70)
    
    samples_file = Path("math500_samples.json")
    if not samples_file.exists():
        print("ERROR: math500_samples.json not found!")
        sys.exit(1)
        
    with open(samples_file, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
        
    samples = all_samples[:num_samples]
    total_q = len(samples)
    print(f"[Benchmark] Loaded {total_q} questions from {samples_file.name}\n")
    
    # Initialize solver
    solver = V4Solver(solver_name="phi4-mini:latest")
    
    # Separate directories for logs/traces per question
    baseline_trace_dir = Path("results") / "traces" / "baseline_phi4_mini_parallel"
    v4_trace_dir = Path("results") / "traces" / "v4_final_phi4_mini_parallel"
    baseline_trace_dir.mkdir(parents=True, exist_ok=True)
    v4_trace_dir.mkdir(parents=True, exist_ok=True)
    
    summary_path = Path("results") / "benchmark_baseline_vs_v4_summary_parallel.json"
    
    baseline_correct = 0
    v4_correct = 0
    baseline_latencies = []
    v4_latencies = []
    v4_agreements = []
    
    start_total_time = time.time()
    
    for i, sample in enumerate(samples):
        q_text = sample["question"]
        gt_answer = sample["answer"]
        
        print(f"\n[{i+1:3d}/{total_q}] ----------------------------------------------------")
        print(f"Q: {q_text[:75]}...")
        print(f"Ground Truth: {gt_answer}")
        
        # 1. RUN BASELINE (k=1)
        b_trace_file = baseline_trace_dir / f"q{i:03d}.json"
        if b_trace_file.exists():
            with open(b_trace_file, "r", encoding="utf-8") as f:
                b_entry = json.load(f)
            b_correct = b_entry["correct"]
            b_lat = b_entry["latency_seconds"]
            print(f"  [Baseline k=1] (Cached) Correct: {b_correct} | Ans: {b_entry['predicted_answer'][:40]} | Latency: {b_lat:.2f}s")
        else:
            try:
                b_res = solver.solve_self_consistent(question=q_text, k=1)
                b_correct = check_correctness(b_res["majority_answer"], gt_answer)
                b_lat = b_res["latency_seconds"]
                b_entry = {
                    "sample_id": i,
                    "question": q_text,
                    "predicted_answer": b_res["majority_answer"],
                    "boxed_answer": b_res["boxed_answers"][0] if b_res["boxed_answers"] else "",
                    "ground_truth": gt_answer,
                    "correct": b_correct,
                    "latency_seconds": b_lat,
                    "k": 1
                }
                with open(b_trace_file, "w", encoding="utf-8") as f:
                    json.dump(b_entry, f, indent=2)
                verdict = "✓ CORRECT" if b_correct else "✗ WRONG"
                print(f"  [Baseline k=1] {verdict} | Ans: {b_entry['boxed_answer']} | Latency: {b_lat:.2f}s")
            except Exception as e:
                print(f"  [Baseline k=1] ERROR: {e}")
                b_correct = False
                b_lat = 0.0
                
        # 2. RUN V4 ARCH (k=3 + Budget Forcing + Symbolic Clustering)
        v4_trace_file = v4_trace_dir / f"q{i:03d}.json"
        if v4_trace_file.exists():
            with open(v4_trace_file, "r", encoding="utf-8") as f:
                v4_entry = json.load(f)
            v_correct = v4_entry["correct"]
            v_lat = v4_entry["latency_seconds"]
            v_agree = v4_entry["agreement_rate"]
            print(f"  [V4 Arch  k={k_v4}] (Cached) Correct: {v_correct} | Agreement: {v_agree:.2f} | Ans: {v4_entry['predicted_answer'][:40]} | Latency: {v_lat:.2f}s")
        else:
            try:
                v4_res = solver.solve_self_consistent(question=q_text, k=k_v4)
                v_correct = check_correctness(v4_res["majority_answer"], gt_answer)
                v_lat = v4_res["latency_seconds"]
                v_agree = v4_res["agreement_rate"]
                v4_entry = {
                    "sample_id": i,
                    "question": q_text,
                    "predicted_answer": v4_res["majority_answer"],
                    "boxed_answers": v4_res["boxed_answers"],
                    "agreement_rate": v_agree,
                    "ground_truth": gt_answer,
                    "correct": v_correct,
                    "latency_seconds": v_lat,
                    "k": k_v4
                }
                with open(v4_trace_file, "w", encoding="utf-8") as f:
                    json.dump(v4_entry, f, indent=2)
                verdict = "✓ CORRECT" if v_correct else "✗ WRONG"
                print(f"  [V4 Arch  k={k_v4}] {verdict} (Agreement: {v_agree:.2f}) | Latency: {v_lat:.2f}s")
            except Exception as e:
                print(f"  [V4 Arch  k={k_v4}] ERROR: {e}")
                v_correct = False
                v_lat = 0.0
                v_agree = 0.0
                
        if b_correct: baseline_correct += 1
        if v_correct: v4_correct += 1
        baseline_latencies.append(b_lat)
        v4_latencies.append(v_lat)
        v4_agreements.append(v_agree)
        
        # Save rolling progress every question
        evaluated_so_far = i + 1
        b_acc_so_far = (baseline_correct / evaluated_so_far) * 100
        v4_acc_so_far = (v4_correct / evaluated_so_far) * 100
        
        progress_data = {
            "evaluated_samples": evaluated_so_far,
            "total_samples": total_q,
            "baseline_accuracy_percent": b_acc_so_far,
            "v4_accuracy_percent": v4_acc_so_far,
            "accuracy_delta_percent": v4_acc_so_far - b_acc_so_far,
            "baseline_mean_latency_s": float(np.mean(baseline_latencies)),
            "v4_mean_latency_s": float(np.mean(v4_latencies)),
            "v4_mean_agreement_rate": float(np.mean(v4_agreements)),
            "elapsed_seconds": time.time() - start_total_time
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(progress_data, f, indent=2)
            
        print(f"  --> Progress: [{evaluated_so_far}/{total_q}] | Baseline: {b_acc_so_far:.1f}% vs V4: {v4_acc_so_far:.1f}% (Δ: {v4_acc_so_far - b_acc_so_far:+.1f}%)")

    # FINAL REPORT
    total_time = time.time() - start_total_time
    final_b_acc = (baseline_correct / total_q) * 100
    final_v4_acc = (v4_correct / total_q) * 100
    
    print("\n" + "=" * 70)
    print("                    FINAL BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Total Questions: {total_q} | Total Runtime: {total_time:.1f}s ({total_time/3600:.2f}h)")
    print(f"Baseline Phi-4-mini (k=1):  {final_b_acc:.2f}% ({baseline_correct}/{total_q}) | Avg Latency: {np.mean(baseline_latencies):.2f}s")
    print(f"Our V4 Architecture (k={k_v4}): {final_v4_acc:.2f}% ({v4_correct}/{total_q}) | Avg Latency: {np.mean(v4_latencies):.2f}s")
    print(f"Net Accuracy Gain:         {final_v4_acc - final_b_acc:+.2f}%")
    print(f"Mean Agreement Rate:       {np.mean(v4_agreements):.3f}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    run_overnight_benchmark(num_samples=500, k_v4=3, seed=42)
