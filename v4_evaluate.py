import sys
import io

# Fix Windows unicode printing errors
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import json
import time
import numpy as np
import torch
from v4_solver import V4Solver
from pathlib import Path

def evaluate_v4(
    num_samples: int = 50,
    k_max: int = 3,
    prm_mode: str = "off",
    seed: int = 42,
    test_name: str = "test",
    solver_name: str = "phi4-mini:latest"
):
    """Evaluate V4 with self-consistency and agreement-based health"""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING V4 (SELF-CONSISTENCY)")
    print(f"Model: {solver_name} | Samples: {num_samples} | k_max: {k_max} | seed: {seed}")
    print(f"{'='*60}\n")
    
    # Map common model aliases
    resolved_model = solver_name
    if resolved_model in ["phi-4-mini:latest", "phi-4-mini"]:
        resolved_model = "phi4-mini:latest"
    elif resolved_model in ["phi-3-small:latest", "phi-3-small", "phi3-small:latest", "phi3:small"]:
        resolved_model = "phi3.5:latest"
        
    solver = V4Solver(solver_name=resolved_model)
    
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
            "k_max": k_max,
            "prm_mode": prm_mode,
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
        trace_folder = Path("results") / "traces"
        trace_folder.mkdir(parents=True, exist_ok=True)
        trace_file = trace_folder / f"{test_name}_q{i}.json"
        
        # Resume capability: skip if already evaluated
        if trace_file.exists():
            try:
                with open(trace_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                correct += 1 if cached.get("correct") else 0
                all_components["agreement_rate"].append(cached.get("agreement_rate", 0))
                all_latencies.append(cached.get("latency_seconds", 0))
                total_latency += cached.get("latency_seconds", 0)
                results["results"].append(cached)
                print(f"[{i+1:3d}/{num_samples}] {sample['question'][:60]}... (SKIPPED - Already Evaluated)")
                continue
            except Exception:
                pass # If file is corrupted, re-evaluate
                
        print(f"[{i+1:3d}/{num_samples}] {sample['question'][:60]}...", flush=True)
        
        import gc; gc.collect(); torch.cuda.empty_cache()
        torch.manual_seed(seed + i)
        
        try:
            result = solver.solve_self_consistent(
                question=sample["question"],
                k_max=k_max,
                prm_mode=prm_mode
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
                "k_max": result["k_max"],
                "samples_used": result["samples_used"],
                "confidence_tier": result["confidence_tier"],
                "tie_break_applied": result["tie_break_applied"],
                "force_continue_applied": result["force_continue_applied"],
                "prm_mode": result["prm_mode"],
                "prm_calls_made": result["prm_calls_made"],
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

def normalize_latex(s: str) -> str:
    """
    Pre-normalize LaTeX expressions so that math_verify.parse() and string
    fallback can handle shorthand notations and cosmetic differences.
    """
    import re

    # 1. Unicode math symbols → LaTeX equivalents
    unicode_map = {
        '\u03c0': '\\pi', '\u03b1': '\\alpha', '\u03b2': '\\beta',
        '\u03b3': '\\gamma', '\u03b4': '\\delta', '\u03b8': '\\theta',
        '\u03bb': '\\lambda', '\u03bc': '\\mu', '\u03c3': '\\sigma',
        '\u03c6': '\\phi', '\u03c9': '\\omega', '\u221e': '\\infty',
        '\u221a': '\\sqrt', '\u00b2': '^{2}', '\u00b3': '^{3}',
        '\u2264': '\\le', '\u2265': '\\ge', '\u2260': '\\ne',
        '\u00d7': '\\times', '\u00f7': '\\div', '\u2212': '-',
        '\u2026': '\\ldots',
    }
    for uc, latex in unicode_map.items():
        s = s.replace(uc, latex)

    # 2. Expand shorthand \frac, \sqrt, \binom (e.g. \frac12 → \frac{1}{2})
    #    Handles: \frac43, \frac 5 9, \fracab, \frac1{2}, \frac{1}2
    def expand_cmd2(match):
        """Expand a two-argument LaTeX command like \\frac or \\binom."""
        cmd = match.group(1)  # e.g. 'frac'
        rest = match.group(2)
        args = []
        i = 0
        while len(args) < 2 and i < len(rest):
            # skip whitespace between arguments
            while i < len(rest) and rest[i] == ' ':
                i += 1
            if i >= len(rest):
                break
            if rest[i] == '{':
                # already braced, find matching close
                depth = 1
                start = i + 1
                i += 1
                while i < len(rest) and depth > 0:
                    if rest[i] == '{': depth += 1
                    elif rest[i] == '}': depth -= 1
                    i += 1
                args.append(rest[start:i-1])
            else:
                # single character argument
                args.append(rest[i])
                i += 1
        remainder = rest[i:]
        if len(args) == 2:
            return f'\\{cmd}{{{args[0]}}}{{{args[1]}}}{remainder}'
        return match.group(0)  # can't expand, return original

    s = re.sub(r'\\(frac|binom|tfrac|dfrac|cfrac)\s*([^\\{\s](?:[^\\]|\\[a-zA-Z]+)*|{[^}]*}[^\\{\s]?|{[^}]*}{[^}]*}|.{0,20})', expand_cmd2, s)

    # 3. Expand shorthand \sqrt (e.g. \sqrt2 → \sqrt{2})
    s = re.sub(r'\\sqrt\s*([^{\s\\])', r'\\sqrt{\1}', s)

    # 4. Strip unit suffixes: \text{ cm}, \text{cm}, \text{ degrees}, etc.
    s = re.sub(r'\\text\s*\{\s*(cm|m|km|in|ft|yd|mi|kg|g|mg|lb|oz|s|min|hr|degrees?|°)\s*\}', '', s)

    # 5. Strip standalone percent sign: 10\% → 10
    s = re.sub(r'\\%', '', s)

    # 6. Strip \text{...} wrapper around single letters or short text (e.g. \text{(E)} → E)
    s = re.sub(r'\\text\s*\{\s*\(?([A-Za-z0-9]+)\)?\s*\}', r'\1', s)

    # 7. Strip variable prefix: "x = 5" → "5", but only for simple "var = value" patterns
    s = re.sub(r'^[a-zA-Z]\s*=\s*', '', s.strip())

    # 8. Strip degree symbol suffix: 90^\circ → 90, 46° → 46
    s = re.sub(r'\s*\\?\^\\?circ\b', '', s)
    s = re.sub(r'\s*°', '', s)

    return s.strip()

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

    # Normalize both sides before comparison
    pred_norm = normalize_latex(pred_str)
    gt_norm = normalize_latex(gt_str)

    # Try math_verify on normalized strings first
    try:
        pred_parsed = parse(pred_norm, parsing_timeout=0)
        gt_parsed = parse(gt_norm, parsing_timeout=0)
        if verify(gt_parsed, pred_parsed, timeout_seconds=0):
            return True
    except Exception:
        pass

    # Try math_verify on original strings as fallback
    try:
        pred_parsed = parse(pred_str, parsing_timeout=0)
        gt_parsed = parse(gt_str, parsing_timeout=0)
        if verify(gt_parsed, pred_parsed, timeout_seconds=0):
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

    if clean(pred_str) == clean(gt_str) and bool(pred_str.strip()):
        return True

    # Also try clean on normalized versions
    if clean(pred_norm) == clean(gt_norm) and bool(pred_norm.strip()):
        return True

    return False

if __name__ == "__main__":
    evaluate_v4(num_samples=100, k_max=3, prm_mode="off", seed=42, test_name="math500_eval_100q")
