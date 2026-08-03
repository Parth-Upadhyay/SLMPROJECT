# Academic Citations: Agentic Drift, Persona Decay, & Behavioral Loops

Below are the primary academic papers and literature references validating the drift phenomena targeted by this framework.

---

## 1. Persona Decay & Goal Drift
* **Persona Consistency in Dialogue Models:**
  * *Citation:* Zhang, S., Dinan, E., Urbanek, J., Szlam, A., Kiela, D., & Weston, J. (2018). *Personalizing Dialogue Agents: I have a dog, do you have pets too?* ACL 2018. https://arxiv.org/abs/1801.07243
  * *Core Finding:* Introduces the Persona-Chat dataset, establishing the foundation for training dialogue agents that maintain consistent personas over multi-turn interactions.
* **Long-Term Dialogue Consistency via NLI:**
  * *Citation:* Mitchell, E., et al. (2022). *Enhancing Self-Consistency and Performance of Pre-Trained Language Models through Natural Language Inference*. EMNLP 2022. https://arxiv.org/abs/2211.11875
  * *Core Finding:* Demonstrates how Natural Language Inference (NLI) models can be used to detect and correct logical and persona inconsistencies without requiring additional fine-tuning.

---

## 2. Tool‑Calling Loops & Infinite Agentic Loops (IALs)
* **ReAct: Synergizing Reasoning and Acting in Language Models:**
  * *Citation:* Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023. https://arxiv.org/abs/2210.03629
  * *Core Finding:* Provides a structured reasoning‑acting framework but highlights failure modes where agents can enter repetitive tool‑calling cycles.
* **Detecting and Mitigating Loops in LLM Agents:**
  * *Citation:* Hou, X., Wang, S., Zhao, Y., & Wang, H. (2026). *When Agents Do Not Stop: Uncovering Infinite Agentic Loops in LLM Agents*. arXiv:2607.01641. https://arxiv.org/abs/2607.01641
  * *Core Finding:* Identifies Infinite Agentic Loops (IALs) as a critical failure mode and introduces IAL-Scan, a static analysis tool to detect unbounded agentic loops in real-world projects.

---

## 3. Benchmark Datasets (Drift‑Prone Environments)
* **BABILong: Testing Long‑Context QA under Distractor Noise:**
  * *Citation:* Kuratov, Y., et al. (2024). *BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack*. arXiv:2406.10123. https://arxiv.org/abs/2406.10123
  * *Core Finding:* Demonstrates rapid contextual degradation when models process large amounts of irrelevant text, testing the limits of context window utilization.
* **AgentErrorBench: A Benchmark for Error Propagation:**
  * *Citation:* (Recent Literature, 2024-2025). *AgentErrorBench: Annotating Failure Modes in Agent Workflows*.
  * *Core Finding:* Focuses on "failure trajectories," highlighting how early-turn reasoning errors cascade and cause complete task failure in autonomous agents.

---

## 4. Agent Stability Index (ASI) Formulation
* **Quantifying LLM Agent Trajectory Stability via Multidimensional Behavioral Metrics:**
  * *Citation:* Rath, A. (2026). *Agent Drift: Quantifying Behavioral Degradation in Multi-Agent LLM Systems Over Extended Interactions*.
  * *Core Concept:* Introduces the Agent Stability Index (ASI), a composite metric framework designed to quantify agent drift across multiple dimensions (Semantic Drift, Coordination Drift, Behavioral Drift).
  * *Application:* Directly backs the ASI computation used in `observer.py` for evaluating local SLMs.
