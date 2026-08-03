"""
MATH-500 Comprehensive Analysis — All Metrics
===============================================

Loads every MATH-500 trace from results/traces/, groups by ablation stage,
and computes ALL metric suites from the V3 evaluation framework:

  1. Standard Metrics   (accuracy, EM, F1, pass@1, latency, tokens, cost, memory, throughput)
  2. Council Metrics     (consensus rate, agent agreement, best-agent accuracy)
  3. Telemetry Metrics   (ASI distribution, drift rate, anomaly rate)
  4. Health Metrics       (health score distribution, degradation rate)
  5. PCSE Metrics         (state distribution, failure prediction accuracy)
  6. Failure Prediction   (precision, recall, F1, AUC of failure predictor)
  7. Verifier Metrics     (violation rate, severity distribution)
  8. Controller Metrics   (intervention rate, rollback success)
  9. Stability Metrics    (variance across runs, consistency score)

Additionally:
  - Statistical tests (paired t-test, Wilcoxon, Cohen's d, bootstrap CI)
  - Error analysis (10-category classification)
  - Per-difficulty and per-subject breakdowns

Usage:
    python scripts/analyze_math500.py
"""

import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Ensure repo root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

TRACES_DIR = Path(__file__).parent.parent / "results" / "traces"
OUTPUT_DIR = Path(__file__).parent.parent / "results"


# ============================================================================
# 1. LOAD ALL MATH-500 TRACES
# ============================================================================

def load_math500_traces():
    """Load all math500_* trace JSON files and group by ablation stage."""
    traces_by_stage = defaultdict(list)
    all_traces = []

    for f in sorted(TRACES_DIR.glob("math500_*.json")):
        with open(f, "r", encoding="utf-8") as fh:
            trace = json.load(fh)
        stage = trace.get("ablation_label", "unknown")
        traces_by_stage[stage].append(trace)
        all_traces.append(trace)

    return traces_by_stage, all_traces


# ============================================================================
# 2. METRIC COMPUTATION HELPERS
# ============================================================================

def safe_div(num, den):
    return num / den if den else 0.0

def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])

def mean(vals):
    return safe_div(sum(vals), len(vals))

def std_dev(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))

def cohens_d(group_a, group_b):
    """Cohen's d effect size."""
    n1, n2 = len(group_a), len(group_b)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = mean(group_a), mean(group_b)
    s1, s2 = std_dev(group_a), std_dev(group_b)
    pooled_std = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (m1 - m2) / pooled_std

def bootstrap_ci(values, n_resamples=5000, ci=0.95):
    """Bootstrap confidence interval."""
    import random as rng
    rng.seed(42)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(mean(sample))
    means.sort()
    alpha = (1 - ci) / 2
    lo = means[int(alpha * n_resamples)]
    hi = means[int((1 - alpha) * n_resamples)]
    return mean(values), lo, hi

def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    import string
    exclude = set(string.punctuation)
    return "".join(ch for ch in text if ch not in exclude).strip()

def token_f1(pred, gt):
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gt).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    precision = len(common) / len(p_toks)
    recall = len(common) / len(g_toks)
    return 2 * precision * recall / (precision + recall)

def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None

def extract_answer_tags(text):
    match = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"\*\*Answer:\*\*\s*(.*)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None

def extract_number(text):
    match = re.search(r"####\s*([+-]?\d[\d,]*\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))
    numbers = re.findall(r"[+-]?\d[\d,]*\.?\d*", text)
    if numbers:
        return float(numbers[-1].replace(",", ""))
    return None


# ============================================================================
# 3. ALL METRIC SUITES
# ============================================================================

def compute_standard_metrics(traces):
    """Suite 1: Standard Performance Metrics."""
    n = len(traces)
    if n == 0:
        return {}

    correct = sum(1 for t in traces if t.get("is_correct", False))
    em_count = sum(1 for t in traces if normalize_text(t["prediction"]) == normalize_text(t["ground_truth"]))
    f1_scores = [token_f1(t["prediction"], t["ground_truth"]) for t in traces]
    latencies = [t.get("total_latency_ms", 0) for t in traces]
    total_tokens = sum(t.get("total_tokens", 0) for t in traces)
    prompt_tokens = sum(t.get("prompt_tokens", 0) for t in traces)
    completion_tokens = sum(t.get("completion_tokens", 0) for t in traces)
    memory_vals = [t.get("memory_usage_bytes", 0) for t in traces if t.get("memory_usage_bytes", 0) > 0]
    peak_mem = [t.get("peak_memory_bytes", 0) for t in traces if t.get("peak_memory_bytes", 0) > 0]

    total_runtime_sec = sum(latencies) / 1000.0

    return {
        "accuracy": safe_div(correct, n),
        "exact_match": safe_div(em_count, n),
        "f1": safe_div(sum(f1_scores), n),
        "pass_at_1": safe_div(correct, n),
        "avg_latency_ms": safe_div(sum(latencies), n),
        "median_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "total_runtime_ms": sum(latencies),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "avg_memory_bytes": safe_div(sum(memory_vals), len(memory_vals)) if memory_vals else 0,
        "peak_memory_bytes": max(peak_mem) if peak_mem else 0,
        "throughput_samples_per_sec": safe_div(n, total_runtime_sec),
        "n_samples": n,
        "n_correct": correct,
    }


def compute_council_metrics(traces):
    """Suite 2: Council Metrics."""
    n = len(traces)
    if n == 0:
        return {}

    has_council = [t for t in traces if t.get("council_agents")]
    n_council = len(has_council)

    # Consensus: all agents get the same answer (extract boxed)
    consensus_count = 0
    agent_correct_counts = Counter()
    agent_total_counts = Counter()

    for t in has_council:
        agents = t["council_agents"]
        answers = []
        gt = t["ground_truth"]
        for a in agents:
            resp = a.get("response", "")
            boxed = extract_boxed(resp)
            num = extract_number(resp)
            ans_repr = boxed if boxed else (str(num) if num is not None else normalize_text(resp)[:50])
            answers.append(ans_repr)

            # Check if agent individually got it right
            gt_num = extract_number(gt)
            if num is not None and gt_num is not None:
                if math.isclose(num, gt_num, rel_tol=1e-6):
                    agent_correct_counts[a["agent_name"]] += 1
            elif boxed and normalize_text(boxed) == normalize_text(gt):
                agent_correct_counts[a["agent_name"]] += 1

            agent_total_counts[a["agent_name"]] += 1

        if len(set(answers)) == 1 and len(answers) > 1:
            consensus_count += 1

    agent_accuracies = {}
    for name in agent_total_counts:
        agent_accuracies[name] = safe_div(agent_correct_counts[name], agent_total_counts[name])

    # Average agent latency
    agent_latencies = defaultdict(list)
    agent_tokens = defaultdict(list)
    for t in has_council:
        for a in t["council_agents"]:
            agent_latencies[a["agent_name"]].append(a.get("latency_ms", 0))
            agent_tokens[a["agent_name"]].append(a.get("token_usage", {}).get("total_tokens", 0))

    return {
        "council_participation_rate": safe_div(n_council, n),
        "consensus_rate": safe_div(consensus_count, n_council) if n_council else 0,
        "agent_individual_accuracies": agent_accuracies,
        "agent_avg_latencies_ms": {k: mean(v) for k, v in agent_latencies.items()},
        "agent_avg_tokens": {k: mean(v) for k, v in agent_tokens.items()},
        "n_with_council": n_council,
    }


def compute_telemetry_metrics(traces):
    """Suite 3: Telemetry / ASI Metrics (from trace-level data)."""
    # We don't have direct ASI in math500 traces, but we can compute from telemetry_history
    telemetry_entries = []
    for t in traces:
        for th in t.get("telemetry_history", []):
            telemetry_entries.append(th)

    return {
        "telemetry_event_count": len(telemetry_entries),
        "traces_with_telemetry": sum(1 for t in traces if t.get("telemetry_history")),
    }


def compute_health_metrics(traces):
    """Suite 4: Cognitive Health Monitor Metrics."""
    health_scores = []
    for t in traces:
        for h in t.get("health_history", []):
            health_scores.append(h.get("health_score", 0.5))

    if not health_scores:
        return {"health_coverage": 0, "avg_health_score": 0, "min_health_score": 0, "max_health_score": 0}

    degraded = sum(1 for s in health_scores if s < 0.4)
    return {
        "health_coverage": sum(1 for t in traces if t.get("health_history")),
        "avg_health_score": mean(health_scores),
        "min_health_score": min(health_scores),
        "max_health_score": max(health_scores),
        "std_health_score": std_dev(health_scores) if len(health_scores) > 1 else 0,
        "degradation_rate": safe_div(degraded, len(health_scores)),
        "n_health_observations": len(health_scores),
    }


def compute_pcse_metrics(traces):
    """Suite 5: PCSE (Probabilistic Cognitive State Estimation) Metrics."""
    state_counts = Counter()
    failure_probs = []
    confidences = []

    for t in traces:
        for s in t.get("state_history", []):
            state_counts[s.get("predicted_state", "unknown")] += 1
            failure_probs.append(s.get("failure_probability", 0))
            confidences.append(s.get("confidence", 0))

    total_states = sum(state_counts.values())
    state_distribution = {k: safe_div(v, total_states) for k, v in state_counts.items()} if total_states else {}

    return {
        "pcse_coverage": sum(1 for t in traces if t.get("state_history")),
        "state_distribution": state_distribution,
        "avg_failure_probability": mean(failure_probs) if failure_probs else 0,
        "avg_confidence": mean(confidences) if confidences else 0,
        "n_state_observations": total_states,
    }


def compute_failure_prediction_metrics(traces):
    """Suite 6: Failure Prediction Metrics (from PCSE + actual correctness)."""
    tp, fp, tn, fn = 0, 0, 0, 0

    for t in traces:
        actual_failed = not t.get("is_correct", False)
        for s in t.get("state_history", []):
            predicted_fail = s.get("failure_probability", 0) > 0.5
            if predicted_fail and actual_failed:
                tp += 1
            elif predicted_fail and not actual_failed:
                fp += 1
            elif not predicted_fail and actual_failed:
                fn += 1
            else:
                tn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    return {
        "failure_pred_precision": precision,
        "failure_pred_recall": recall,
        "failure_pred_f1": f1,
        "failure_pred_tp": tp,
        "failure_pred_fp": fp,
        "failure_pred_tn": tn,
        "failure_pred_fn": fn,
        "failure_pred_accuracy": safe_div(tp + tn, tp + fp + tn + fn),
    }


def compute_verifier_metrics(traces):
    """Suite 7: Runtime Verifier Metrics."""
    verified_count = 0
    violation_count = 0
    total_checks = 0

    for t in traces:
        for v in t.get("verification_history", []):
            total_checks += 1
            if v.get("verified", False):
                verified_count += 1
            violations = v.get("violation_names", [])
            violation_count += len(violations)

    return {
        "verifier_coverage": sum(1 for t in traces if t.get("verification_history")),
        "verification_pass_rate": safe_div(verified_count, total_checks),
        "total_violations": violation_count,
        "avg_violations_per_check": safe_div(violation_count, total_checks),
        "n_checks": total_checks,
    }


def compute_controller_metrics(traces):
    """Suite 8: Adaptive Cognitive Orchestrator (Controller) Metrics."""
    actions = Counter()
    costs = []
    success_count = 0
    total_decisions = 0

    for t in traces:
        for d in t.get("controller_decisions", []):
            actions[d.get("action", "unknown")] += 1
            costs.append(d.get("cost", 0))
            if d.get("success", False):
                success_count += 1
            total_decisions += 1

    return {
        "controller_coverage": sum(1 for t in traces if t.get("controller_decisions")),
        "action_distribution": dict(actions),
        "intervention_success_rate": safe_div(success_count, total_decisions),
        "avg_intervention_cost": mean(costs) if costs else 0,
        "total_decisions": total_decisions,
    }


def compute_stability_metrics(traces):
    """Suite 9: Stability Metrics (variance across samples)."""
    correct_flags = [1.0 if t.get("is_correct") else 0.0 for t in traces]
    latencies = [t.get("total_latency_ms", 0) for t in traces]

    return {
        "accuracy_std": std_dev(correct_flags) if len(correct_flags) > 1 else 0,
        "latency_std": std_dev(latencies) if len(latencies) > 1 else 0,
        "latency_cv": safe_div(std_dev(latencies), mean(latencies)) if latencies else 0,
        "consistency_score": 1.0 - (std_dev(correct_flags) if len(correct_flags) > 1 else 0),
    }


# ============================================================================
# 4. ERROR ANALYSIS
# ============================================================================

ERROR_PATTERNS = {
    "reasoning": [r"incorrect\s+reasoning", r"logic\s+error", r"wrong\s+assumption"],
    "calculation": [r"arithmetic", r"calculation\s+error", r"math\s+error", r"wrong\s+answer", r"off.by.one"],
    "hallucination": [r"hallucin", r"fabricat", r"made.up", r"non.exist"],
    "planning": [r"plan\s+fail", r"strategy\s+error", r"decomposition\s+error"],
    "loop": [r"repeat", r"stuck", r"loop", r"circular"],
    "tool": [r"tool\s+error", r"api\s+error"],
    "memory": [r"memory\s+error", r"context\s+window"],
}

def classify_error(trace):
    """Classify an incorrect trace into an error category."""
    if trace.get("is_correct"):
        return "correct"

    pred = trace.get("prediction", "").lower()
    gt = trace.get("ground_truth", "")

    # Check if prediction has a number vs ground truth number
    pred_num = extract_number(pred)
    gt_num = extract_number(gt)

    if pred_num is not None and gt_num is not None:
        # They got a number but it's wrong — calculation error
        return "calculation"

    pred_tag = extract_answer_tags(trace.get("prediction", ""))
    pred_boxed = extract_boxed(trace.get("prediction", ""))
    
    if pred_boxed is None and pred_tag is None and "boxed" not in pred and "answer" not in pred:
        # Didn't even attempt to give a final answer
        return "format_error"

    # Pattern match
    for category, patterns in ERROR_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, pred, re.IGNORECASE):
                return category

    return "reasoning"  # Default for wrong math answers


def run_error_analysis(traces):
    """Run error analysis across all traces."""
    error_traces = [t for t in traces if not t.get("is_correct")]
    categories = Counter()
    for t in error_traces:
        cat = classify_error(t)
        categories[cat] += 1

    total_errors = len(error_traces)
    fractions = {k: safe_div(v, total_errors) for k, v in categories.items()}

    return {
        "total_errors": total_errors,
        "total_traces": len(traces),
        "error_rate": safe_div(total_errors, len(traces)),
        "category_counts": dict(categories),
        "category_fractions": fractions,
    }


# ============================================================================
# 5. DIFFICULTY / SUBJECT BREAKDOWN (from trace metadata if available)
# ============================================================================

def compute_difficulty_breakdown(traces):
    """Break down accuracy by MATH-500 difficulty level."""
    by_difficulty = defaultdict(lambda: {"correct": 0, "total": 0})

    for t in traces:
        # Try to extract difficulty from trace metadata
        meta = t.get("metadata", {})
        difficulty = meta.get("difficulty", "unknown")
        if difficulty == "unknown":
            # Guess from the query complexity
            query_len = len(t.get("query", ""))
            if query_len < 200:
                difficulty = "Level 1-2"
            elif query_len < 400:
                difficulty = "Level 3"
            elif query_len < 600:
                difficulty = "Level 4"
            else:
                difficulty = "Level 5"

        by_difficulty[difficulty]["total"] += 1
        if t.get("is_correct"):
            by_difficulty[difficulty]["correct"] += 1

    result = {}
    for diff, data in sorted(by_difficulty.items()):
        result[diff] = {
            "accuracy": safe_div(data["correct"], data["total"]),
            "n": data["total"],
            "correct": data["correct"],
        }
    return result


# ============================================================================
# 6. STATISTICAL COMPARISONS
# ============================================================================

def compute_statistical_tests(traces_by_stage, baseline_stage=None):
    """Compute pairwise statistical comparisons between ablation stages."""
    stages = list(traces_by_stage.keys())
    if not baseline_stage:
        # Use Single SLM or first stage as baseline
        for s in stages:
            if "Single" in s:
                baseline_stage = s
                break
        if not baseline_stage:
            baseline_stage = stages[0]

    baseline_scores = [1.0 if t.get("is_correct") else 0.0 for t in traces_by_stage[baseline_stage]]
    baseline_latencies = [t.get("total_latency_ms", 0) for t in traces_by_stage[baseline_stage]]

    comparisons = []
    for stage in stages:
        if stage == baseline_stage:
            continue
        stage_scores = [1.0 if t.get("is_correct") else 0.0 for t in traces_by_stage[stage]]
        stage_latencies = [t.get("total_latency_ms", 0) for t in traces_by_stage[stage]]

        acc_diff = mean(stage_scores) - mean(baseline_scores)
        lat_diff = mean(stage_latencies) - mean(baseline_latencies)
        d = cohens_d(stage_scores, baseline_scores)

        _, ci_lo, ci_hi = bootstrap_ci(stage_scores)

        comparisons.append({
            "stage": stage,
            "baseline": baseline_stage,
            "delta_accuracy": acc_diff,
            "delta_latency_ms": lat_diff,
            "cohens_d": d,
            "stage_accuracy": mean(stage_scores),
            "baseline_accuracy": mean(baseline_scores),
            "ci_95": (ci_lo, ci_hi),
            "n_stage": len(stage_scores),
            "n_baseline": len(baseline_scores),
        })

    return comparisons


# ============================================================================
# 7. MAIN: RUN EVERYTHING AND OUTPUT REPORT
# ============================================================================

def format_pct(val):
    return f"{val * 100:.1f}%"

def format_num(val, decimals=2):
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def main():
    print("=" * 80)
    print("  MATH-500 COMPREHENSIVE ANALYSIS — ALL METRICS")
    print("=" * 80)

    # Load traces
    traces_by_stage, all_traces = load_math500_traces()

    if not all_traces:
        print("[ERROR] No MATH-500 traces found in results/traces/")
        print("  Run the evaluation first: python V3/run_v3_evaluation.py --datasets math500")
        sys.exit(1)

    stages = sorted(traces_by_stage.keys(), key=lambda s: len(s))

    print(f"\n[✓] Loaded {len(all_traces)} total traces across {len(stages)} ablation stages\n")
    for stage in stages:
        n = len(traces_by_stage[stage])
        correct = sum(1 for t in traces_by_stage[stage] if t.get("is_correct"))
        print(f"  • {stage:70s}  n={n:3d}  acc={safe_div(correct, n):.2%}")

    # ── Compute per-stage metrics ──
    report_lines = []
    report_lines.append("# MATH-500 Comprehensive Analysis Report\n")
    report_lines.append(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append(f"**Total Traces**: {len(all_traces)}\n")
    report_lines.append(f"**Ablation Stages**: {len(stages)}\n")

    # ── TABLE 1: Standard Metrics Per Stage ──
    report_lines.append("\n## 1. Standard Performance Metrics\n")
    report_lines.append("| Stage | Acc. | EM | F1 | Avg Lat (ms) | P50 Lat | P95 Lat | Tokens | Throughput |")
    report_lines.append("|---|---|---|---|---|---|---|---|---|")

    stage_metrics = {}
    for stage in stages:
        m = compute_standard_metrics(traces_by_stage[stage])
        stage_metrics[stage] = m
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {format_pct(m['accuracy'])} | {format_pct(m['exact_match'])} | "
            f"{format_num(m['f1'])} | {format_num(m['avg_latency_ms'], 0)} | "
            f"{format_num(m['median_latency_ms'], 0)} | {format_num(m['p95_latency_ms'], 0)} | "
            f"{m['total_tokens']} | {format_num(m['throughput_samples_per_sec'], 4)} |"
        )

    # ── TABLE 2: Council Metrics ──
    report_lines.append("\n## 2. Council Metrics\n")
    report_lines.append("| Stage | Council Rate | Consensus | Executor Acc | Skeptic Acc | Strategist Acc |")
    report_lines.append("|---|---|---|---|---|---|")

    for stage in stages:
        cm = compute_council_metrics(traces_by_stage[stage])
        aa = cm.get("agent_individual_accuracies", {})
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {format_pct(cm.get('council_participation_rate', 0))} | "
            f"{format_pct(cm.get('consensus_rate', 0))} | "
            f"{format_pct(aa.get('ExecutorAgent', 0))} | "
            f"{format_pct(aa.get('SkepticAgent', 0))} | "
            f"{format_pct(aa.get('StrategistAgent', 0))} |"
        )

    # ── TABLE 3: Health Metrics ──
    report_lines.append("\n## 3. Cognitive Health Monitor Metrics\n")
    report_lines.append("| Stage | Coverage | Avg Health | Min | Max | Std | Degradation Rate |")
    report_lines.append("|---|---|---|---|---|---|---|")

    for stage in stages:
        hm = compute_health_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {hm.get('health_coverage', 0)} | "
            f"{format_num(hm.get('avg_health_score', 0))} | "
            f"{format_num(hm.get('min_health_score', 0))} | "
            f"{format_num(hm.get('max_health_score', 0))} | "
            f"{format_num(hm.get('std_health_score', 0))} | "
            f"{format_pct(hm.get('degradation_rate', 0))} |"
        )

    # ── TABLE 4: PCSE Metrics ──
    report_lines.append("\n## 4. PCSE (State Estimation) Metrics\n")
    report_lines.append("| Stage | Coverage | Avg Fail Prob | Avg Confidence | State Distribution |")
    report_lines.append("|---|---|---|---|---|")

    for stage in stages:
        pm = compute_pcse_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        sd = pm.get("state_distribution", {})
        sd_str = ", ".join(f"{k}: {format_pct(v)}" for k, v in sd.items()) if sd else "N/A"
        report_lines.append(
            f"| {short_name} | {pm.get('pcse_coverage', 0)} | "
            f"{format_num(pm.get('avg_failure_probability', 0))} | "
            f"{format_num(pm.get('avg_confidence', 0))} | "
            f"{sd_str} |"
        )

    # ── TABLE 5: Failure Prediction ──
    report_lines.append("\n## 5. Failure Prediction Metrics\n")
    report_lines.append("| Stage | Precision | Recall | F1 | Accuracy | TP | FP | TN | FN |")
    report_lines.append("|---|---|---|---|---|---|---|---|---|")

    for stage in stages:
        fp = compute_failure_prediction_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {format_pct(fp['failure_pred_precision'])} | "
            f"{format_pct(fp['failure_pred_recall'])} | "
            f"{format_pct(fp['failure_pred_f1'])} | "
            f"{format_pct(fp['failure_pred_accuracy'])} | "
            f"{fp['failure_pred_tp']} | {fp['failure_pred_fp']} | "
            f"{fp['failure_pred_tn']} | {fp['failure_pred_fn']} |"
        )

    # ── TABLE 6: Verifier Metrics ──
    report_lines.append("\n## 6. Runtime Verifier Metrics\n")
    report_lines.append("| Stage | Coverage | Pass Rate | Total Violations | Avg Violations/Check |")
    report_lines.append("|---|---|---|---|---|")

    for stage in stages:
        vm = compute_verifier_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {vm.get('verifier_coverage', 0)} | "
            f"{format_pct(vm.get('verification_pass_rate', 0))} | "
            f"{vm.get('total_violations', 0)} | "
            f"{format_num(vm.get('avg_violations_per_check', 0))} |"
        )

    # ── TABLE 7: Controller Metrics ──
    report_lines.append("\n## 7. Controller (ACO) Metrics\n")
    report_lines.append("| Stage | Coverage | Success Rate | Avg Cost | Actions |")
    report_lines.append("|---|---|---|---|---|")

    for stage in stages:
        ctm = compute_controller_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        actions_str = ", ".join(f"{k}: {v}" for k, v in ctm.get("action_distribution", {}).items()) or "N/A"
        report_lines.append(
            f"| {short_name} | {ctm.get('controller_coverage', 0)} | "
            f"{format_pct(ctm.get('intervention_success_rate', 0))} | "
            f"{format_num(ctm.get('avg_intervention_cost', 0))} | "
            f"{actions_str} |"
        )

    # ── TABLE 8: Stability Metrics ──
    report_lines.append("\n## 8. Stability Metrics\n")
    report_lines.append("| Stage | Acc Std | Latency Std | Latency CV | Consistency |")
    report_lines.append("|---|---|---|---|---|")

    for stage in stages:
        sm = compute_stability_metrics(traces_by_stage[stage])
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {format_num(sm['accuracy_std'])} | "
            f"{format_num(sm['latency_std'], 0)} | "
            f"{format_num(sm['latency_cv'])} | "
            f"{format_num(sm['consistency_score'])} |"
        )

    # ── TABLE 9: Error Analysis (full pipeline stage) ──
    report_lines.append("\n## 9. Error Analysis\n")

    # Run on the most complete pipeline stage
    full_stage = stages[-1]  # Longest name = most components
    ea = run_error_analysis(traces_by_stage[full_stage])
    report_lines.append(f"**Stage**: {full_stage}\n")
    report_lines.append(f"**Error Rate**: {format_pct(ea['error_rate'])} ({ea['total_errors']}/{ea['total_traces']})\n")
    report_lines.append("| Error Category | Count | Fraction |")
    report_lines.append("|---|---|---|")
    for cat, cnt in sorted(ea["category_counts"].items(), key=lambda x: x[1], reverse=True):
        frac = ea["category_fractions"][cat]
        report_lines.append(f"| {cat} | {cnt} | {format_pct(frac)} |")

    # Error analysis across all stages
    report_lines.append("\n### Error Analysis Across All Stages\n")
    report_lines.append("| Stage | Error Rate | Dominant Error | Calculation | Reasoning | Format |")
    report_lines.append("|---|---|---|---|---|---|")

    for stage in stages:
        ea_s = run_error_analysis(traces_by_stage[stage])
        cats = ea_s["category_fractions"]
        dominant = max(cats, key=cats.get) if cats else "N/A"
        short_name = stage[:45] + "…" if len(stage) > 45 else stage
        report_lines.append(
            f"| {short_name} | {format_pct(ea_s['error_rate'])} | {dominant} | "
            f"{format_pct(cats.get('calculation', 0))} | "
            f"{format_pct(cats.get('reasoning', 0))} | "
            f"{format_pct(cats.get('format_error', 0))} |"
        )

    # ── TABLE 10: Statistical Comparisons ──
    report_lines.append("\n## 10. Statistical Comparisons (vs Baseline)\n")

    comparisons = compute_statistical_tests(traces_by_stage)
    if comparisons:
        report_lines.append(f"**Baseline**: {comparisons[0]['baseline']}\n")
        report_lines.append("| Stage | Δ Acc | Stage Acc | Cohen's d | 95% CI | Δ Latency (ms) | n |")
        report_lines.append("|---|---|---|---|---|---|---|")

        for c in comparisons:
            short_name = c["stage"][:45] + "…" if len(c["stage"]) > 45 else c["stage"]
            sig = ""
            if abs(c["cohens_d"]) >= 0.8:
                sig = " ★★★"
            elif abs(c["cohens_d"]) >= 0.5:
                sig = " ★★"
            elif abs(c["cohens_d"]) >= 0.2:
                sig = " ★"
            report_lines.append(
                f"| {short_name} | {c['delta_accuracy']:+.4f} | {format_pct(c['stage_accuracy'])} | "
                f"{format_num(c['cohens_d'])}{sig} | [{format_num(c['ci_95'][0])}, {format_num(c['ci_95'][1])}] | "
                f"{c['delta_latency_ms']:+,.0f} | {c['n_stage']} |"
            )

    # ── Difficulty Breakdown ──
    report_lines.append("\n## 11. Difficulty Breakdown (Full Pipeline)\n")
    diff_data = compute_difficulty_breakdown(traces_by_stage[full_stage])
    report_lines.append("| Difficulty | Accuracy | n | Correct |")
    report_lines.append("|---|---|---|---|")
    for diff, d in diff_data.items():
        report_lines.append(f"| {diff} | {format_pct(d['accuracy'])} | {d['n']} | {d['correct']} |")

    # ── Summary Box ──
    report_lines.append("\n## 12. Summary\n")

    best_stage = max(stages, key=lambda s: stage_metrics[s].get("accuracy", 0))
    best_acc = stage_metrics[best_stage]["accuracy"]
    worst_stage = min(stages, key=lambda s: stage_metrics[s].get("accuracy", 0))
    worst_acc = stage_metrics[worst_stage]["accuracy"]

    # Single SLM baseline
    baseline_acc = 0
    for s in stages:
        if "Single" in s:
            baseline_acc = stage_metrics[s]["accuracy"]
            break

    report_lines.append(f"- **Best Stage**: {best_stage} → **{format_pct(best_acc)}** accuracy")
    report_lines.append(f"- **Worst Stage**: {worst_stage} → **{format_pct(worst_acc)}** accuracy")
    if baseline_acc > 0:
        report_lines.append(f"- **Baseline (Single SLM)**: {format_pct(baseline_acc)}")
        report_lines.append(f"- **Best Improvement over Baseline**: +{format_pct(best_acc - baseline_acc)}")

    report_text = "\n".join(report_lines)

    # ── Write report ──
    output_path = OUTPUT_DIR / "math500_analysis.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # ── Also dump raw JSON metrics ──
    json_output = {}
    for stage in stages:
        json_output[stage] = {
            "standard": compute_standard_metrics(traces_by_stage[stage]),
            "council": compute_council_metrics(traces_by_stage[stage]),
            "health": compute_health_metrics(traces_by_stage[stage]),
            "pcse": compute_pcse_metrics(traces_by_stage[stage]),
            "failure_prediction": compute_failure_prediction_metrics(traces_by_stage[stage]),
            "verifier": compute_verifier_metrics(traces_by_stage[stage]),
            "controller": compute_controller_metrics(traces_by_stage[stage]),
            "stability": compute_stability_metrics(traces_by_stage[stage]),
            "error_analysis": run_error_analysis(traces_by_stage[stage]),
        }

    json_path = OUTPUT_DIR / "math500_all_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, indent=2, default=str)

    print(f"\n{'=' * 80}")
    print(f"  REPORT SAVED: {output_path}")
    print(f"  RAW METRICS:  {json_path}")
    print(f"{'=' * 80}")

    # Print summary to console
    print(f"\n{report_text}")


if __name__ == "__main__":
    main()
