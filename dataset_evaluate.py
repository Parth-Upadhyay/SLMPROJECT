"""
Multi-dataset, multi-model evaluation engine.
Handles: MATH-500, GSM8K, GPQA
- Each dataset has its own grader
- Results saved under: results_sprint/{dataset}/{model_key}_k{k}_final.json
- Per-question traces: results_sprint/{dataset}/traces/{test_name}_q{i}.json
- Robust grading: always logs ALL results even when grading uncertain
"""
import sys, io
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import json
import time
import re
import numpy as np
from pathlib import Path

# ============================================================
# GRADING FUNCTIONS (one per dataset)
# ============================================================

def _extract_boxed(text: str) -> str:
    """Extract content of last \\boxed{...}"""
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


def _normalize_latex(s: str) -> str:
    """From v4_evaluate.py – LaTeX normalization."""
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
    s = re.sub(r'\\(frac|binom|tfrac|dfrac|cfrac)\s*([^\\{\s](?:[^\\]|\\[a-zA-Z]+)*|{[^}]*}[^\\{\s]?|{[^}]*}{[^}]*}|.{0,20})', _expand_cmd2, s)
    s = re.sub(r'\\sqrt\s*([^{\s\\])', r'\\sqrt{\1}', s)
    s = re.sub(r'\\text\s*\{\s*(cm|m|km|in|ft|yd|mi|kg|g|mg|lb|oz|s|min|hr|degrees?|°)\s*\}', '', s)
    s = re.sub(r'\\%', '', s)
    s = re.sub(r'\\text\s*\{\s*\(?([A-Za-z0-9]+)\)?\s*\}', r'\1', s)
    s = re.sub(r'^[a-zA-Z]\s*=\s*', '', s.strip())
    s = re.sub(r'\s*\\?\^\\?circ\b', '', s)
    s = re.sub(r'\s*°', '', s)
    return s.strip()


def _expand_cmd2(match):
    cmd = match.group(1)
    rest = match.group(2)
    args, i = [], 0
    while len(args) < 2 and i < len(rest):
        while i < len(rest) and rest[i] == ' ':
            i += 1
        if i >= len(rest):
            break
        if rest[i] == '{':
            depth, start = 1, i + 1
            i += 1
            while i < len(rest) and depth > 0:
                if rest[i] == '{': depth += 1
                elif rest[i] == '}': depth -= 1
                i += 1
            args.append(rest[start:i-1])
        else:
            args.append(rest[i]); i += 1
    remainder = rest[i:]
    if len(args) == 2:
        return f'\\{cmd}{{{args[0]}}}{{{args[1]}}}{remainder}'
    return match.group(0)


def grade_math500(predicted_text: str, ground_truth: str) -> dict:
    """Multi-level grader for MATH-500. Always returns a result dict."""
    pred_str = _extract_boxed(predicted_text)
    gt_str = ground_truth

    pred_norm = _normalize_latex(pred_str)
    gt_norm = _normalize_latex(gt_str)

    grading_method = "unknown"
    is_correct = False

    # Level 1: math_verify on normalized
    try:
        from math_verify import parse, verify
        pp = parse(pred_norm, parsing_timeout=0)
        gp = parse(gt_norm, parsing_timeout=0)
        result = verify(gp, pp, timeout_seconds=0)
        if result:
            is_correct = True
            grading_method = "math_verify_normalized"
    except Exception:
        pass

    # Level 2: math_verify on raw
    if not is_correct:
        try:
            from math_verify import parse, verify
            pp = parse(pred_str, parsing_timeout=0)
            gp = parse(gt_str, parsing_timeout=0)
            if verify(gp, pp, timeout_seconds=0):
                is_correct = True
                grading_method = "math_verify_raw"
        except Exception:
            pass

    # Level 3: string fallback
    if not is_correct:
        def clean(s):
            s = s.lower()
            for tok in ['\\left', '\\right', '\\!', '\\,', '\\ ', '\\text{', '\\dfrac{',
                        '\\tfrac{', '\\cfrac{', '\\frac{', ' ', ',', '$']:
                s = s.replace(tok, '' if not tok.endswith('{') else '(')
            s = s.replace('}', ')')
            return s.strip()

        if clean(pred_str) == clean(gt_str) and bool(pred_str.strip()):
            is_correct = True
            grading_method = "string_exact_clean"
        elif clean(pred_norm) == clean(gt_norm) and bool(pred_norm.strip()):
            is_correct = True
            grading_method = "string_exact_normalized"
        else:
            grading_method = "all_failed"

    return {
        "correct": is_correct,
        "grading_method": grading_method,
        "predicted_extracted": pred_str,
        "predicted_normalized": pred_norm,
        "gt_normalized": gt_norm,
    }


def grade_gsm8k(predicted_text: str, ground_truth: str) -> dict:
    """
    GSM8K grader. Ground truth is a number string like '42' or '1,234'.
    Extract the final numeric answer from predicted text.
    Always logs result even if grading fails.
    """
    def extract_number(text: str) -> str:
        # Try \\boxed{} first
        boxed = _extract_boxed(text)
        n = re.sub(r'[^0-9.\-/]', '', boxed)
        if n:
            return n
        # Find last number-like token
        nums = re.findall(r'-?\d[\d,]*\.?\d*', text)
        if nums:
            return nums[-1].replace(',', '')
        return boxed.strip()

    pred_num = extract_number(predicted_text).replace(',', '')
    gt_clean = ground_truth.strip().replace(',', '').strip()

    grading_method = "string_numeric"
    is_correct = False

    # Numeric match
    try:
        if float(pred_num) == float(gt_clean):
            is_correct = True
            grading_method = "float_match"
    except (ValueError, TypeError):
        pass

    # String match fallback
    if not is_correct:
        if pred_num.strip() == gt_clean.strip() and bool(pred_num.strip()):
            is_correct = True
            grading_method = "string_match"
        else:
            grading_method = "all_failed"

    return {
        "correct": is_correct,
        "grading_method": grading_method,
        "predicted_extracted": pred_num,
        "ground_truth_clean": gt_clean,
    }


def grade_gpqa(predicted_text: str, ground_truth: str, choices: dict = None) -> dict:
    """
    GPQA grader. Ground truth is a letter (A/B/C/D).
    Extract the predicted letter from the response.
    Always logs result even if grading fails.
    """
    text = predicted_text.strip()
    gt_letter = ground_truth.strip().upper()

    # Try to find (A), (B), (C), (D) or boxed letter or last standalone letter
    # Pattern 1: explicit choice marker like "(A)" "Answer: B" "**A**" or "\\boxed{A}"
    patterns = [
        r'\\boxed\{([A-D])\}',
        r'(?:answer|choice|option|select)[\s:]*\(?([A-D])\)?',
        r'\(([A-D])\)\s*(?:is correct|is the answer)',
        r'^([A-D])\b',
        r'\b([A-D])\b',
    ]
    pred_letter = None
    grading_method = "not_found"
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            pred_letter = m.group(1).upper()
            grading_method = f"regex_{pat[:20]}"
            break

    # Fallback: check if answer text appears verbatim
    if pred_letter is None and choices:
        gt_text = choices.get(gt_letter, "").lower()
        if gt_text and gt_text[:30].lower() in text.lower():
            pred_letter = gt_letter
            grading_method = "text_match_gt"
        else:
            for letter, choice_text in choices.items():
                if choice_text.lower()[:30] in text.lower():
                    pred_letter = letter
                    grading_method = "text_match_choice"
                    break

    is_correct = (pred_letter == gt_letter) if pred_letter else False
    if pred_letter is None:
        grading_method = "all_failed"

    return {
        "correct": is_correct,
        "grading_method": grading_method,
        "predicted_letter": pred_letter,
        "ground_truth_letter": gt_letter,
    }


# ============================================================
# DATASET GRADER REGISTRY
# ============================================================
GRADERS = {
    "math500": grade_math500,
    "gsm8k": grade_gsm8k,
    "gpqa": grade_gpqa,
}


def get_grader(dataset: str):
    key = dataset.lower().replace("-", "").replace("_", "")
    for k, fn in GRADERS.items():
        if k in key or key in k:
            return fn
    return grade_math500  # safe default


# ============================================================
# MULTI-DATASET EVALUATE FUNCTION
# ============================================================
def evaluate_dataset(
    dataset: str,
    samples_file: str,
    solver_name: str = "phi4-mini:latest",
    num_samples: int = 500,
    k_max: int = 3,
    seed: int = 42,
    results_base_dir: str = "results_sprint",
):
    """
    Evaluate one (dataset, model, k) combination.
    Results are saved under: results_base_dir/{dataset}/{model_key}_k{k_max}_final.json
    Traces:                   results_base_dir/{dataset}/traces/{test_name}_q{i}.json
    """
    from v4_solver import V4Solver

    # Resolve model name
    model_alias_map = {
        "phi-4-mini:latest": "phi4-mini:latest",
        "phi-4-mini": "phi4-mini:latest",
        "phi-3-small:latest": "phi3.5:latest",
        "phi-3-small": "phi3.5:latest",
    }
    resolved_model = model_alias_map.get(solver_name, solver_name)

    # Derive model key from name
    model_key = (resolved_model
                 .replace(":", "_").replace(".", "_")
                 .replace("-", "_").replace("/", "_"))

    test_name = f"{model_key}_k{k_max}"
    dataset_key = dataset.lower().replace("-", "_")

    # Output dirs
    base = Path(results_base_dir) / dataset_key
    base.mkdir(parents=True, exist_ok=True)
    traces_dir = base / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    out_file = base / f"{test_name}_final.json"

    print(f"\n{'='*60}")
    print(f"EVALUATING [{dataset.upper()}] | Model: {resolved_model} | k={k_max}")
    print(f"Output dir: {base}")
    print(f"{'='*60}\n")

    # Load dataset
    with open(samples_file, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    if len(all_samples) < num_samples:
        num_samples = len(all_samples)
    samples = all_samples[:num_samples]
    print(f"Loaded {len(samples)} samples from {samples_file}\n")

    grader = get_grader(dataset_key)
    solver = V4Solver(solver_name=resolved_model)

    results_list = []
    correct = 0
    total_latency = 0.0
    all_latencies = []
    all_agreements = []

    from tqdm import tqdm
    for i, sample in tqdm(enumerate(samples), total=len(samples), desc=f"[{dataset}] k={k_max}"):
        trace_file = traces_dir / f"{test_name}_q{i}.json"

        # Resume: skip if already done
        if trace_file.exists():
            try:
                with open(trace_file, "r", encoding="utf-8") as tf:
                    cached = json.load(tf)
                if cached.get("correct") is not None:
                    correct += 1 if cached["correct"] else 0
                    all_agreements.append(cached.get("agreement_rate", 0.0))
                    all_latencies.append(cached.get("latency_seconds", 0.0))
                    total_latency += cached.get("latency_seconds", 0.0)
                    results_list.append(cached)
                    continue
            except Exception:
                pass

        print(f"[{i+1:3d}/{len(samples)}] {sample['question'][:70]}...", flush=True)

        result_entry = {
            "sample_id": i,
            "dataset": dataset_key,
            "question": sample["question"],
            "ground_truth": sample["answer"],
            "solver": resolved_model,
            "k_max": k_max,
            # Filled in below
            "predicted_answer": None,
            "boxed_answers": [],
            "agreement_rate": 0.0,
            "samples_used": 0,
            "confidence_tier": "UNKNOWN",
            "latency_seconds": 0.0,
            "correct": None,
            "grading_detail": {},
            "error": None,
        }

        try:
            sc_result = solver.solve_self_consistent(
                question=sample["question"],
                k_max=k_max,
                prm_mode="off",
            )

            choices = sample.get("choices", None)
            grade_result = grader(sc_result["majority_answer"], sample["answer"], *([choices] if grader == grade_gpqa else []))
            
            is_correct = grade_result["correct"]

            result_entry.update({
                "predicted_answer": sc_result["majority_answer"],
                "boxed_answers": sc_result.get("boxed_answers", []),
                "agreement_rate": float(sc_result["agreement_rate"]),
                "samples_used": sc_result["samples_used"],
                "confidence_tier": sc_result["confidence_tier"],
                "latency_seconds": float(sc_result["latency_seconds"]),
                "correct": is_correct,
                "grading_detail": grade_result,
                "error": None,
            })

            correct += 1 if is_correct else 0
            all_agreements.append(result_entry["agreement_rate"])
            all_latencies.append(result_entry["latency_seconds"])
            total_latency += result_entry["latency_seconds"]

            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            print(f"     {status} | Agreement: {sc_result['agreement_rate']:.2f} | Grade: {grade_result.get('grading_method', '?')}")

        except Exception as e:
            result_entry["error"] = str(e)
            result_entry["correct"] = False
            print(f"     ✗ ERROR: {e}")

        results_list.append(result_entry)
        # Always write per-question trace immediately
        with open(trace_file, "w", encoding="utf-8") as tf:
            json.dump(result_entry, tf, indent=2)

    # Compute metrics
    n_valid = len([r for r in results_list if r.get("correct") is not None])
    accuracy = (correct / n_valid * 100) if n_valid else 0.0
    avg_lat = float(np.mean(all_latencies)) if all_latencies else 0.0
    med_lat = float(np.median(all_latencies)) if all_latencies else 0.0
    p95_lat = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0
    avg_ag = float(np.mean(all_agreements)) if all_agreements else 0.0

    output = {
        "config": {
            "dataset": dataset_key,
            "samples_file": str(samples_file),
            "solver": resolved_model,
            "num_samples": len(samples),
            "k_max": k_max,
            "seed": seed,
            "test_name": test_name,
        },
        "results": results_list,
        "metrics": {
            "accuracy_percent": accuracy,
            "total_correct": correct,
            "total_samples": n_valid,
            "avg_latency_seconds": avg_lat,
            "median_latency_seconds": med_lat,
            "p95_latency_seconds": p95_lat,
            "component_statistics": {
                "agreement_rate": {
                    "mean": avg_ag,
                    "std": float(np.std(all_agreements)) if all_agreements else 0.0,
                    "min": float(np.min(all_agreements)) if all_agreements else 0.0,
                    "max": float(np.max(all_agreements)) if all_agreements else 0.0,
                }
            }
        }
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DONE [{dataset.upper()}] k={k_max}")
    print(f"  Accuracy: {accuracy:.1f}% ({correct}/{n_valid})")
    print(f"  Avg Latency: {avg_lat:.1f}s | Avg Agreement: {avg_ag:.3f}")
    print(f"  Saved: {out_file}")
    print(f"{'='*60}\n")

    return output
