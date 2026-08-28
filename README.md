# Adaptive Self-Voting & Self-Consistency Engine for SLMs

A high-performance framework implementing **Adaptive Self-Voting / Self-Consistency** with **Cognitive Agreement Calibration** for Small Language Models (evaluated on **Microsoft Phi-4-mini 3.8B** across the complete **MATH-500** benchmark).

---

## 📌 Executive Summary & Key Results

Evaluating on the complete 500-question **MATH-500** benchmark:

| Method / Configuration | Samples ($k$) | Overall Accuracy | Correct / Total | Statistical Significance (vs $k=3$) | Total Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy Baseline ($k=1$)** | 1 | **~57.6%** | 220 / 382* | — | ~8.2 hours |
| **Adaptive Voting ($k=3$, PRM-Off)** | 3 | **65.00%** | 325 / 500 | Baseline | 10.37 hours |
| **Adaptive Voting ($k=5$, PRM-Off)** | 5 | **70.60%** | 353 / 500 | **$p = 0.0020$** (Statistically Significant) | 14.63 hours |

*\*Evaluated on 382 common baseline questions.*

### 🎯 Accuracy Calibration by Agreement Rate

The consensus agreement rate provides a **well-calibrated confidence score** for SLM mathematical reasoning:

#### For $k = 5$:
- **Unanimous Agreement ($1.00$)**: **90.2% accuracy** (258 / 286 correct)
- **Strong Majority ($0.80$)**: **89.3% accuracy** (25 / 28 correct)
- **Moderate Majority ($0.60$)**: **71.4% accuracy** (35 / 49 correct)
- **Weak Majority / Plurality ($0.40$)**: **35.6% accuracy** (32 / 90 correct)
- **Low Consensus ($0.20$)**: **6.4% accuracy** (3 / 47 correct)

#### For $k = 3$:
- **Unanimous Agreement ($1.00$)**: **88.8% accuracy** (254 / 286 correct)
- **Majority ($0.67$)**: **66.2% accuracy** (53 / 80 correct)
- **Disagreement ($0.33$)**: **13.4% accuracy** (18 / 134 correct)

### 📊 McNemar's Test for Statistical Significance
- **$k=3$ vs $k=5$ on all 500 questions**:
  - $p\text{-value} = \mathbf{0.0020}$
  - Contingency Table: `[[301, 24], [52, 123]]`
  - $k=5$ fixed 52 errors made by $k=3$, while only introducing 24 regressions.

---

## 🏗 System Architecture

```
                               ┌───────────────────────────┐
                               │       MATH Question       │
                               └─────────────┬─────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       │                                           │
                       ▼                                           ▼
             ┌───────────────────┐                       ┌───────────────────┐
             │ Sample 1 (T=0.7)  │                       │ Sample 2 (T=0.7)  │ ... (Up to K)
             └─────────┬─────────┘                       └─────────┬─────────┘
                       │                                           │
                       └─────────────────────┬─────────────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │  LaTeX Normalization & Parse  │
                             │        (`math_verify`)        │
                             └───────────────┬───────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │   Adaptive Majority Voting    │
                             │  & Agreement Rate Calibration │
                             └───────────────┬───────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │  Final Predicted Boxed Answer │
                             └───────────────────────────────┘
```

---

## 📁 Repository Structure

```
├── v4_solver.py                # Core solver with adaptive sampling, majority voting, & PCSE telemetry
├── v4_evaluate.py              # Robust evaluation harness with math_verify & checkpointing
├── run_adaptive_experiments.py # Runner for k=3 and k=5 full MATH-500 benchmarks
├── analyze_adaptive.py         # Statistical analysis script (McNemar test, accuracy by agreement)
├── v4_slm_baseline.py          # Baseline greedy evaluation script
├── download_math500.py         # Dataset downloader for MATH-500
├── test_grading.py             # Unit tests for answer extraction and grading normalization
├── test_latency.py             # Latency measurement and benchmarking test
├── check_k1.py                 # Evaluator for 0-shot / 1-sample baseline
├── math500_samples.json        # 500-question MATH-500 benchmark dataset
├── v4ogprompt.txt              # Specialized mathematical prompt template
├── V4_Colab_Benchmark.ipynb    # Google Colab notebook for running benchmarks on GPU
├── requirements.txt            # Python dependencies
├── results/
│   ├── traces/                 # Per-question JSON traces (all 500 for k3 and k5)
│   └── benchmark_baseline_vs_v4_summary.json
└── slm_results/
    ├── v4_k3_prm_off.json      # Full aggregate results for k=3
    └── v4_k5_prm_off.json      # Full aggregate results for k=5
```

---

## 🚀 Quickstart & Reproduction

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/Parth-Upadhyay/SLMPROJECT.git
cd SLMPROJECT

# Install required packages
pip install -r requirements.txt
```

### 2. Reproduce Statistical Analysis
Run the statistical analysis directly against the stored 500-question traces:
```bash
python analyze_adaptive.py
```

### 3. Run Experiments from Scratch
To run the $k=3$ and $k=5$ adaptive self-voting evaluation:
```bash
python run_adaptive_experiments.py
```

### 4. Run Greedy Baseline
```bash
python check_k1.py
```
