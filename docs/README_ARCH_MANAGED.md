# Managed Agentic Architecture: Telemetry & Interventions

This document outlines the **Managed (Active Correction) Architecture** of the DriftCatch framework, highlighting the out-of-band telemetry and active intervention playbooks.

---

## 🏗️ Architecture Design

```mermaid
graph TD
    User[User/Simulator] -->|Request| CoreAgent[Core SLM Agent: qwen2.5:3b]
    CoreAgent -->|Action/Output| LogTrace[Runtime Log Trace]
    
    subgraph Out-of-Band Telemetry
        Observer[Telemetry Observer] -->|Reads| LogTrace
        Observer -->|Computes| ASI[Agent Stability Index]
        Observer -->|Checks| Metrics{Drift Limits}
    end
    
    Metrics -->|Drift Alert| Governor[Central Governor]
    
    subgraph Active Interventions
        Governor -->|Semantic/Context Drift| StateStore[Externalized Durable State Persistence]
        Governor -->|Behavioral Loop| Escalation[Fallback Model Escalation: phi4-mini]
    end
    
    StateStore -->|Re-anchored State| CoreAgent
    Escalation -->|Temporary Execution| CoreAgent
```

---

## 🔧 Core Telemetry Observer Modules

### 1. Semantic Drift Observer
*   **Metric:** Cosine distance of prompt response embeddings against the pre-compiled **Golden Persona Vector** (using `nomic-embed-text`).
*   **Formula:** $d_{\text{cosine}}(u, v) = 1.0 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$
*   **Drift Trigger:** Cosine distance $> 0.15$.

### 2. Contextual Drift Observer
*   **Metric:** Context buffer consumption ratio relative to the target model's effective token limits.
*   **Formula:** $r_{\text{context}} = \frac{T_{\text{consumed}}}{4000}$
*   **Drift Trigger:** Context capacity ratio $> 0.60$ (2,400 tokens).

### 3. Behavioral Drift Observer
*   **Metric:** Syntactic schema parser failures and repeating execution patterns.
*   **State Hashing:** Hashing the current goals and active tool invocations:
    $$\text{Hash} = \text{MD5}(\text{goals} \parallel \text{tool\_names} \parallel \text{argument\_keys})$$
*   **Drift Trigger:** 3 consecutive schema failures OR a repeated state hash within a sliding window of the last 4 turns.

---

## 🛠️ Intervention Playbooks

### A. Externalized Durable State Persistence
Rather than leaving the model's history to accumulate indefinitely (which degrades attention and dilutes instructions), the Governor:
1.  Compresses the active dialogue trace.
2.  Structures the agent's core mission, constraints, and current execution milestones into a persistent JSON.
3.  Purges raw historical messages, re-anchoring the context window with the structured JSON metadata at the top.

### B. Fallback Model Escalation (Circuit Breaker)
If the observer detects an infinite tool-calling loop or recursive schema failure, the Governor:
1.  Temporarily routes the next turn's instruction payload to the larger **Fallback Model** (`phi4-mini:latest`).
2.  Allows the fallback model to resolve the error and break the loop.
3.  Resumes target model execution once execution flow is stabilized.
