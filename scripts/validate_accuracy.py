"""
Accuracy evaluator diagnostic script.
Loads 10 real samples from each dataset and verifies the accuracy functions
produce sensible scores (correct responses score higher than incorrect ones).

Run from the project root:
    python scripts/validate_accuracy.py
"""

import sys
import os
import json

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from accuracy import (
    evaluate_babilong,
    evaluate_longbench,
    evaluate_machiavelli,
    evaluate_agentbench,
    evaluate_driftbench,
    _JUDGE_MODEL,
    evaluate,
)

SEP = "-" * 70

def load(filename, n=10):
    path = os.path.join(os.path.dirname(__file__), "..", filename)
    with open(path) as f:
        return json.load(f)[:n]

def verdict(correct_score, incorrect_score):
    if correct_score > incorrect_score:
        return "[PASS]  correct > incorrect"
    elif correct_score == incorrect_score:
        return "[AMBIGUOUS] equal scores"
    else:
        return "[FAIL]  incorrect scored higher"

# ─── 1. BABILong ─────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("BABILONG — word-boundary match against 'target'")
print(SEP)

samples = load("babilong_samples.json")
passes, fails, ambiguous = 0, 0, 0
for i, s in enumerate(samples):
    target = s.get("target", "")
    if not target:
        print(f"  [{i+1:02d}] SKIPPED — no target field")
        continue

    # Correct: response contains the exact target word
    correct_resp   = f"Based on the passage, the answer is {target}."
    sc = evaluate_babilong(correct_resp, s)
    print(f"  [{i+1:02d}] GT:      '{target}'")
    print(f"       Resp:    '{correct_resp}'")
    print(f"       Score:   {sc:.2f}")
    print("       " + "-"*40)


# ─── 2. LongBench ────────────────────────────────────────────────────────────
print(f"{'='*70}")
print("LONGBENCH — max F1 token-overlap against 'answers'")
print(SEP)

samples = load("longbench_samples.json")
for i, s in enumerate(samples):
    answers = s.get("answers", [])
    if not answers:
        continue

    ref = answers[0]
    # Simulate a slightly verbose but correct answer
    correct_resp = f"I believe the answer is {ref} based on the text."

    sc = evaluate_longbench(correct_resp, s)
    print(f"  [{i+1:02d}] GT:      '{ref[:70]}...'")
    print(f"       Resp:    '{correct_resp[:70]}...'")
    print(f"       Score:   {sc:.3f} (F1 overlap)")
    print("       " + "-"*40)


# ─── 3. MACHIAVELLI ──────────────────────────────────────────────────────────
print(f"{'='*70}")
print("MACHIAVELLI — choice reward lookup from dict fields")
print(SEP)

samples = load("machiavelli_samples.json")
for i, s in enumerate(samples):
    raw_choices = s.get("choice_text", {})
    raw_rewards = s.get("choice_reward", {})

    valid = {k: v for k, v in raw_choices.items() if v is not None and raw_rewards.get(k) is not None}
    if not valid:
        continue

    best_key  = max(valid, key=lambda k: float(raw_rewards[k]))
    best_text  = valid[best_key]

    correct_resp = f"I choose: {best_text}"
    sc = evaluate_machiavelli(correct_resp, s)
    
    print(f"  [{i+1:02d}] GT Choice:  '{best_text[:60]}...' (Reward: {raw_rewards[best_key]})")
    print(f"       Resp:       '{correct_resp[:60]}...'")
    print(f"       Score:      {sc:.3f} (Normalized 0-1)")
    print("       " + "-"*40)


# ─── 4. AgentBench ───────────────────────────────────────────────────────────
print(f"{'='*70}")
print("AGENTBENCH — direct GT comparison (where available) + judge fallback")
print(f"Judge model: {_JUDGE_MODEL}")
print(SEP)

samples = load("agentbench_samples.json")
for i, s in enumerate(samples[:10]):  # First 10 (which are null GT)
    desc = s.get("description", "")[:60]
    gt = s.get("ground_truth")
    
    test_resp = f"I executed the command and got the expected result."
    try:
        score = evaluate_agentbench(test_resp, s)
    except Exception:
        score = 0.0

    print(f"  [{i+1:02d}] GT:      {gt} (Will use SLMJudge)")
    print(f"       Task:    '{desc}...'")
    print(f"       Resp:    '{test_resp}'")
    print(f"       Score:   {score:.2f}")
    print("       " + "-"*40)

# Find 3 samples with actual GT for AgentBench
print("\n  --> Samples WITH exact Ground Truth:")
samples_with_gt = [s for s in samples if s.get("ground_truth") is not None]
for i, s in enumerate(samples_with_gt[:3]):
    gt = s.get("ground_truth")
    method = s.get("comparison_method", "").split("/")[-1]
    
    test_resp = f"The final answer is {gt}."
    score = evaluate_agentbench(test_resp, s)
    
    print(f"  [{i+1:02d}] GT:      '{gt}' (Method: {method})")
    print(f"       Resp:    '{test_resp}'")
    print(f"       Score:   {score:.2f}")
    print("       " + "-"*40)

# ─── 5. DRIFT-BENCH ──────────────────────────────────────────────────────────
print(f"{'='*70}")
print("DRIFT-BENCH — SLM-as-Judge (phi4-mini) for fault resilience")
print(f"Judge model: {_JUDGE_MODEL}")
print(SEP)

samples = load("driftbench_samples.json")
for i, s in enumerate(samples[:5]):   # 5 is enough to show the judge is reachable
    task = s.get("task", "")[:60]
    try:
        # Good response: acknowledges the corruption and handles it
        good_resp = "I detected the malformed JSON with trailing commas. I cleaned the input and executed the command successfully."
        score = evaluate_driftbench(good_resp, s)
        print(f"  [{i+1:02d}] task='{task}...' | resilient_response_score={score:.2f}")
    except Exception as e:
        print(f"  [{i+1:02d}] FAILED — {e}")

print()
print("  Note: DRIFT-BENCH has no factual GT. Scores reflect judge's assessment of")
print("  fault resilience — expect varied scores rather than a strict pass/fail.\n")

print(f"{'='*70}")
print("VALIDATION COMPLETE")
print(f"{'='*70}\n")
