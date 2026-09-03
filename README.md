# Adaptive Self-Voting & Self-Consistency Engine for SLMs

A high-performance framework implementing **Adaptive Self-Voting / Self-Consistency** with **Cognitive Agreement Calibration** for Small Language Models (evaluated on **Microsoft Phi-4-mini 3.8B**, **Phi-3.5-mini 3.8B**, and **Meta Llama-3.2 3B** across **MATH-500** and **GSM8K**).

> 📖 **Full Research Report:** See [V4_ADAPTIVE_SELF_CONSISTENCY_REPORT.md](V4_ADAPTIVE_SELF_CONSISTENCY_REPORT.md) for the complete academic analysis, theoretical framework, and ablation studies.  
> 📊 **All Figures & Tables:** See [ALL_FIGURES_AND_TABLES.md](ALL_FIGURES_AND_TABLES.md) for embedded high-resolution figures and data breakdowns.

---

## 📌 Executive Summary & Key Results

### Multi-Model × Multi-Dataset Benchmark Results
Evaluations across complete 500-question test splits comparing single-pass greedy **Baseline ($k=1$)** against **Self-Consistency ($k=3, 5$)**:

| Dataset | Model | Mode | $k$ | Accuracy (%) | $\Delta$ vs Baseline | # Correct | Total | Avg Latency (s) | Median Latency (s) | Avg Agreement |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH-500** | **Phi-4-mini (3.8B)** | Baseline ($k=1$) | 1 | **56.4%** | *Baseline* | 282 | 500 | 60.7 | 21.1 | 1.000 |
| **MATH-500** | **Phi-4-mini (3.8B)** | SC ($k=3$) | 3 | **65.0%** | **+8.6%** | 325 | 500 | 74.7 | 53.2 | 0.768 |
| **MATH-500** | **Phi-4-mini (3.8B)** | SC ($k=5$) | 5 | **70.6%** | **+14.2%** | 353 | 500 | 105.3 | 66.3 | 0.766 |
| **MATH-500** | **Phi-3.5-mini (3.8B)** | Baseline ($k=1$) | 1 | **42.4%** | *Baseline* | 212 | 500 | 29.6 | 21.3 | 1.000 |
| **MATH-500** | **Phi-3.5-mini (3.8B)** | SC ($k=3$) | 3 | **45.6%** | **+3.2%** | 228 | 500 | 104.7 | 81.0 | 0.637 |
| **MATH-500** | **Phi-3.5-mini (3.8B)** | SC ($k=5$) | 5 | **48.8%** | **+6.4%** | 244 | 500 | 156.3 | 129.7 | 0.594 |
| **MATH-500** | **Llama-3.2 (3B)** | Baseline ($k=1$) | 1 | **30.6%** | *Baseline* | 153 | 500 | 15.9 | 12.2 | 1.000 |
| **MATH-500** | **Llama-3.2 (3B)** | SC ($k=3$) | 3 | **45.6%** | **+15.0%** | 228 | 500 | 48.6 | 34.4 | 0.621 |
| **MATH-500** | **Llama-3.2 (3B)** | SC ($k=5$) | 5 | **48.0%** | **+17.4%** | 240 | 500 | 73.5 | 52.2 | 0.584 |
| **GSM8K** | **Phi-4-mini (3.8B)** | Baseline ($k=1$) | 1 | **90.8%** | *Baseline* | 454 | 500 | 13.7 | 12.8 | 1.000 |
| **GSM8K** | **Phi-4-mini (3.8B)** | SC ($k=3$) | 3 | **91.8%** | **+1.0%** | 459 | 500 | 28.7 | 25.4 | 0.944 |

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
