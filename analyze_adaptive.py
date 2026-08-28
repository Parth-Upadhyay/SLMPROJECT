import json
from pathlib import Path
import numpy as np

def mcnemar_test(y_true, y_pred1, y_pred2):
    """
    McNemar's test for comparing two models on the same test set.
    """
    from statsmodels.stats.contingency_tables import mcnemar
    
    # Create contingency table
    #           Model 2 Correct | Model 2 Wrong
    # Model 1 Correct |    a    |      b
    # Model 1 Wrong   |    c    |      d
    
    a = b = c = d = 0
    for y, p1, p2 in zip(y_true, y_pred1, y_pred2):
        if p1 == y and p2 == y:
            a += 1
        elif p1 == y and p2 != y:
            b += 1
        elif p1 != y and p2 == y:
            c += 1
        else:
            d += 1
            
    table = [[a, b], [c, d]]
    result = mcnemar(table, exact=False, correction=True)
    return result.pvalue, table

def load_traces(test_name, max_q=500):
    traces_dir = Path(__file__).resolve().parent / "results" / "traces"
    if not traces_dir.exists():
        traces_dir = Path("results/traces")
    results = {}
    
    # Check if it's the baseline which is stored in a subdirectory
    sub_dir = traces_dir / test_name
    if sub_dir.exists() and sub_dir.is_dir():
        for file in sub_dir.glob("*.json"):
            with open(file, "r") as f:
                data = json.load(f)
                # handle "q000.json" or "q0.json"
                q_str = file.stem.replace("q", "")
                if q_str.isdigit():
                    q_num = int(q_str)
                    results[q_num] = data
        return results
        
    # Otherwise check flat structure in traces_dir
    for file in traces_dir.glob(f"{test_name}_q*.json"):
        with open(file, "r") as f:
            data = json.load(f)
            stem = file.stem
            q_str = stem.replace(f"{test_name}_q", "")
            if q_str.isdigit():
                q_num = int(q_str)
                results[q_num] = data
    return results

def analyze():
    print("="*60)
    print("ADAPTIVE SELF-CONSISTENCY ANALYSIS")
    print("="*60)
    
    runs = ["v4_k3_prm_off", "v4_k5_prm_off", "v4_final_phi4_mini"]
    data = {}
    for run in runs:
        data[run] = load_traces(run)
        print(f"Loaded {len(data[run])} traces for {run}")

    # Find common questions
    common_qs = set(data["v4_k3_prm_off"].keys())
    if data["v4_k5_prm_off"]:
        common_qs = common_qs.intersection(data["v4_k5_prm_off"].keys())
    
    for run in ["v4_k3_prm_off", "v4_k5_prm_off", "v4_final_phi4_mini"]:
        if not data.get(run):
            continue
        traces = list(data[run].values())
        correct = sum(1 for t in traces if t.get("correct", False))
        total = len(traces)
        acc = correct / total * 100 if total else 0
        total_latency = sum(t.get("latency_seconds", 0) for t in traces)
        prm_calls = sum(t.get("prm_calls_made", 0) for t in traces)
        
        print(f"\n--- {run} ---")
        print(f"Overall Accuracy: {acc:.2f}% ({correct}/{total})")
        print(f"Total Wall-Clock Time: {total_latency:.2f}s")
        print(f"Total PRM Calls Made: {prm_calls}")
        
        # Per-agreement bucket
        buckets = {}
        for t in traces:
            rate = float(t.get("agreement_rate", 0))
            # rounding to match expected categories
            if abs(rate - 1.0) < 0.01:
                bucket = "1.0"
            elif abs(rate - 0.8) < 0.05:
                bucket = "0.8"
            elif abs(rate - 0.67) < 0.05 or abs(rate - 0.6) < 0.05:
                bucket = f"{rate:.2f}"
            elif abs(rate - 0.4) < 0.05:
                bucket = "0.4"
            elif abs(rate - 0.33) < 0.05:
                bucket = "0.33"
            elif abs(rate - 0.2) < 0.05:
                bucket = "0.2"
            else:
                bucket = f"{rate:.2f}"
                
            if bucket not in buckets:
                buckets[bucket] = {"correct": 0, "total": 0}
            buckets[bucket]["total"] += 1
            if t.get("correct", False):
                buckets[bucket]["correct"] += 1
                
        print("\nAccuracy by Agreement Rate:")
        for b in sorted(buckets.keys(), reverse=True):
            b_acc = buckets[b]["correct"] / buckets[b]["total"] * 100
            print(f"  {b}: {b_acc:.1f}% ({buckets[b]['correct']}/{buckets[b]['total']})")

    # McNemar's Tests
    print("\n" + "="*60)
    print("MCNEMAR'S TESTS")
    print("="*60)
    
    # v4_k3_prm_off vs v4_final_phi4_mini
    qs_baseline = set(data["v4_k3_prm_off"].keys()).intersection(data["v4_final_phi4_mini"].keys())
    if qs_baseline:
        y_true = [True] * len(qs_baseline) # Ground truth is always True for the test function (we use correct=True/False)
        y_p1 = [data["v4_final_phi4_mini"][q].get("correct", False) for q in qs_baseline]
        y_p2 = [data["v4_k3_prm_off"][q].get("correct", False) for q in qs_baseline]
        
        pval, table = mcnemar_test(y_true, y_p1, y_p2)
        print(f"\n1. v4_final_phi4_mini (PRM full) vs v4_k3_prm_off on {len(qs_baseline)} questions:")
        print(f"   p-value: {pval:.4f}")
        print(f"   Table: {table}")
        
    # v4_k3_prm_off vs v4_k5_prm_off
    if common_qs:
        y_true = [True] * len(common_qs)
        y_p1 = [data["v4_k3_prm_off"][q].get("correct", False) for q in common_qs]
        y_p2 = [data["v4_k5_prm_off"][q].get("correct", False) for q in common_qs]
        
        pval, table = mcnemar_test(y_true, y_p1, y_p2)
        print(f"\n2. v4_k3_prm_off vs v4_k5_prm_off on {len(common_qs)} questions:")
        print(f"   p-value: {pval:.4f}")
        print(f"   Table: {table}")

if __name__ == "__main__":
    analyze()
