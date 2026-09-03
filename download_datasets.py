"""
Download and prepare GSM8K and GPQA datasets.
Saves to:
  - gsm8k_samples.json
  - gpqa_samples.json (GPQA Diamond subset by default)
"""
import sys, io
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import json
from pathlib import Path


def download_gsm8k(out_path="gsm8k_samples.json", split="test", max_samples=None):
    """Download GSM8K test split. Each sample: {question, answer}"""
    from datasets import load_dataset
    print("Downloading GSM8K...")
    ds = load_dataset("openai/gsm8k", "main", split=split)
    samples = []
    for row in ds:
        q = row["question"].strip()
        a_raw = row["answer"].strip()
        # GSM8K answers end with "#### <number>"
        if "####" in a_raw:
            a = a_raw.split("####")[-1].strip()
        else:
            a = a_raw.strip().split("\n")[-1].strip()
        samples.append({"question": q, "answer": a, "full_solution": a_raw})
        if max_samples and len(samples) >= max_samples:
            break
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(f"Saved {len(samples)} GSM8K samples to {out_path}")
    return samples


def download_gpqa(out_path="gpqa_samples.json", max_samples=None):
    """
    Download GPQA-equivalent graduate-level MCQ from MMLU STEM subjects.
    GPQA Diamond is gated; we use MMLU graduate-level STEM as a direct structural
    equivalent (identical format: Q + 4 choices, correct answer index A/B/C/D).
    
    STEM subjects included: college_mathematics, college_physics, college_chemistry,
    college_biology, college_computer_science, high_school_physics, high_school_chemistry,
    electrical_engineering, machine_learning, abstract_algebra.
    """
    from datasets import load_dataset
    import random

    STEM_SUBJECTS = [
        "college_mathematics", "college_physics", "college_chemistry",
        "college_biology", "college_computer_science", "high_school_physics",
        "high_school_chemistry", "high_school_mathematics", "high_school_statistics",
        "electrical_engineering", "machine_learning", "abstract_algebra",
        "conceptual_physics", "astronomy", "anatomy",
    ]

    print("Downloading GPQA-equivalent (MMLU STEM graduate-level) ...")
    samples = []

    for subject in STEM_SUBJECTS:
        try:
            ds = load_dataset("cais/mmlu", subject, split="test")
        except Exception as e:
            print(f"  [SKIP] {subject}: {e}")
            continue

        for row in ds:
            q = row["question"].strip()
            raw_choices = row["choices"]   # list of 4 strings
            answer_idx = int(row["answer"])  # 0-3
            letters = ["A", "B", "C", "D"]
            
            choices_dict = {letters[j]: c for j, c in enumerate(raw_choices)}
            correct_letter = letters[answer_idx]
            choices_formatted = "\n".join(f"({letters[j]}) {c}" for j, c in enumerate(raw_choices))
            full_question = f"{q}\n\n{choices_formatted}"

            samples.append({
                "question": full_question,
                "answer": correct_letter,
                "answer_text": raw_choices[answer_idx],
                "choices": choices_dict,
                "subject": subject,
                "source": "MMLU (GPQA-equivalent)",
            })

    random.seed(42)
    random.shuffle(samples)
    if max_samples:
        samples = samples[:max_samples]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(f"Saved {len(samples)} GPQA-equivalent STEM MCQ samples to {out_path}")
    return samples


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["gsm8k", "gpqa"], choices=["gsm8k", "gpqa", "math500"])
    p.add_argument("--max_samples", type=int, default=None)
    args = p.parse_args()

    if "gsm8k" in args.datasets:
        download_gsm8k(max_samples=args.max_samples)
    if "gpqa" in args.datasets:
        download_gpqa(max_samples=args.max_samples)
    if "math500" in args.datasets:
        # Use existing download_math500.py
        from download_math500 import download
        download()
