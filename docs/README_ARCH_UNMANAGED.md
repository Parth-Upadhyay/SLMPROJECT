# Unmanaged Agentic Architecture: Default Execution Profile

This document outlines the **Unmanaged (Raw Execution) Architecture** of the DriftCatch framework, highlighting the absence of out-of-band telemetry and active intervention playbooks.

---

## 🏗️ Architecture Design

```mermaid
graph TD
    User[User/Simulator] -->|Request| CoreAgent[Core SLM Agent: qwen2.5:3b]
    CoreAgent -->|Action/Output| LogTrace[Runtime Log Trace]
    
    subgraph Out-of-Band Telemetry (Passive Observation)
        Observer[Telemetry Observer] -->|Reads| LogTrace
        Observer -->|Computes| ASI[Agent Stability Index]
        Observer -->|Checks| Metrics{Drift Limits}
    end
    
    Metrics -.->|Alert Ignored| Governor[No Central Governor]
    
    subgraph Absence of Interventions
        Governor -.->|No Semantic/Context Correction| StateStore[No Externalized State Persistence]
        Governor -.->|No Behavioral Loop Correction| Escalation[No Fallback Model Escalation]
    end
    
    StateStore -.->|Unbounded Context Growth| CoreAgent
    Escalation -.->|Stuck in Execution Loop| CoreAgent
```

---

## 🔧 Core Telemetry Observer Modules (Active, but Ignored)

### 1. Semantic Drift Observer
*   **Metric:** Cosine distance of prompt response embeddings against the pre-compiled **Golden Persona Vector** (using `nomic-embed-text`).
*   **Formula:** $d_{\text{cosine}}(u, v) = 1.0 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$
*   **Drift Trigger:** Cosine distance $> 0.15$. *(Ignored)*

### 2. Contextual Drift Observer
*   **Metric:** Context buffer consumption ratio relative to the target model's effective token limits.
*   **Formula:** $r_{\text{context}} = \frac{T_{\text{consumed}}}{4000}$
*   **Drift Trigger:** Context capacity ratio $> 0.60$ (2,400 tokens). *(Ignored)*

### 3. Behavioral Drift Observer
*   **Metric:** Syntactic schema parser failures and repeating execution patterns.
*   **State Hashing:** Hashing the current goals and active tool invocations.
*   **Drift Trigger:** 3 consecutive schema failures OR a repeated state hash within a sliding window. *(Ignored)*

---

## 🛠️ Intervention Playbooks (Disabled)

### A. Externalized Durable State Persistence (Absent)
Rather than cleanly managing state, the model's history is allowed to accumulate indefinitely:
1.  No compression of the active dialogue trace.
2.  No structured persistence of the agent's core mission or milestones.
3.  No purging of raw historical messages. The context window remains cluttered and un-anchored.

### B. Fallback Model Escalation (Absent)
If the agent enters an infinite tool-calling loop or recursive schema failure:
1.  No routing to a larger Fallback Model.
2.  No error resolution to break the loop.
3.  The target model crashes or times out after exceeding the turn limits.
