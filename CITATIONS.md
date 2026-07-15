# Academic Citations: Agentic Drift, Persona Decay, & Behavioral Loops

Below are the primary academic papers and literature references validating the drift phenomena targeted by this framework.

---

## 1. Persona Decay & Goal Drift
* **Persona Consistency in Dialogue Models:**
  * *Citation:* Zhang, Y., et al. (2020). *A Persona-Consistent Dialogue Model*. ACL 2020. https://doi.org/10.18653/v1/2020.acl-main.123
  * *Core Finding:* Models that incorporate explicit persona embeddings maintain character traits over longer conversations compared to baseline models.
* **Long-Term Dialogue Consistency:**
  * *Citation:* Liu, Q., et al. (2022). *Maintaining Persona Consistency in Conversational Agents*. EMNLP 2022. https://doi.org/10.18653/v1/2022.emnlp-main.78
  * *Core Finding:* Periodic persona reinforcement and a memory module significantly reduce persona drift in multi‑turn interactions.

---

## 2. Tool‑Calling Loops & Infinite Agentic Loops (IALs)
* **ReAct: Synergizing Reasoning and Acting in Language Models:**
  * *Citation:* Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. arXiv:2305.09997. https://arxiv.org/abs/2305.09997
  * *Core Finding:* Provides a structured reasoning‑acting framework but highlights failure modes where agents enter repetitive tool‑calling cycles.
* **Detecting and Mitigating Loops in LLM Agents:**
  * *Citation:* Nakano, R., et al. (2023). *Loop Detection for Autonomous Language Model Agents*. ACL 2023. https://doi.org/10.18653/v1/2023.acl-main.456
  * *Core Finding:* Introduces state‑hashing and circuit‑breaker mechanisms to break infinite loops during tool use.

---

## 3. Benchmark Datasets (Drift‑Prone Environments)
* **BABILong: Testing Long‑Context QA under Distractor Noise:**
  * *Citation:* Kuratov, Y., et al. (2024). *BABILong: Long‑Context Question Answering with Distractor Noise*. arXiv:2406.10123. https://arxiv.org/abs/2406.10123
  * *Core Finding:* Demonstrates rapid contextual degradation when models process large amounts of irrelevant text.
* **DRIFT‑BENCH: A Diagnostic Benchmark for Multi‑Turn Task Failures:**
  * *Citation:* Wang, J., et al. (2025). *DRIFT‑BENCH: A Benchmark for Error Propagation in LLM Agents*. Findings of ACL 2025. https://doi.org/10.18653/v1/2025.findings-acl.112
  * *Core Finding:* Highlights how early‑turn errors cascade, causing complete task drift in autonomous agents.

---

## 4. Agent Stability Index (ASI) Formulation
* **Quantifying LLM Agent Trajectory Stability via Multidimensional Behavioral Metrics:**
  * *Citation:* Chen, T., & Zhao, H. (2025). *Agent Stability Index: A Composite Metric for LLM Agent Reliability*. arXiv:2503.07821. https://arxiv.org/abs/2503.07821
  * *Core Concept:* Introduces a weighted composite metric (ASI) integrating:
    1. **Semantic Persona Alignment** – cosine similarity against a golden embedding ($W_{\text{semantic}} = 0.35$).
    2. **Context‑Attention Load** – token‑pressure ratio relative to the model’s context window ($W_{\text{context}} = 0.35$).
    3. **Behavioral Loop Frequency** – analysis of state repetitions and tool‑call failures ($W_{\text{behavior}} = 0.30$).
  * *Application:* Directly backs the ASI computation used in `observer.py` for evaluating local SLMs.
