# V2 Council Mode Consensus Architecture

This document outlines the architecture of the **V2 Heterogeneous Council Mode Consensus Framework** implemented in `V2/`.

---

## 🏗️ System Architecture

```mermaid
graph TD
    UserQuery[User Query / Input Prompt] --> Triage{TriageAgent}
    
    Triage -->|Simple Conversational Query| FastPath[Fast Path: Single Executor Pass]
    Triage -->|Complex Reasoning / Task| CouncilSwarm[CouncilSwarm: Stage 2 Expert Generation]
    
    subgraph Stage 2: Parallel Heterogeneous Swarm (asyncio.gather)
        CouncilSwarm --> RoleExec["[Executor Agent]<br/>Model: TARGET_MODEL (e.g. qwen2.5:3b)"]
        CouncilSwarm --> RoleSkep["[Skeptic Agent]<br/>Model: FALLBACK_MODEL (e.g. phi4-mini:latest)"]
        CouncilSwarm --> RoleStrat["[Strategist Agent]<br/>Model: TARGET_MODEL (e.g. qwen2.5:3b)"]
    end
    
    RoleExec -->|Direct Solution| Synthesizer["[Synthesizer: Stage 3 Synthesis]<br/>Model: TARGET_MODEL"]
    RoleSkep -->|Critique & Risks| Synthesizer
    RoleStrat -->|Logical Plan & Schema| Synthesizer
    
    subgraph Telemetry & Bus Integration
        RoleExec -->|AgentMessage| AgentBus[AsynchronousAgentBus]
        RoleSkep -->|AgentMessage| AgentBus
        RoleStrat -->|AgentMessage| AgentBus
        Synthesizer -->|Final AgentMessage| AgentBus
        AgentBus --> Interceptor[Telemetry Interceptor]
        Interceptor --> Observer[TelemetryObserver]
        Observer --> Metrics["Metrics: ASI, SCR, CFR"]
    end
    
    FastPath --> FinalOutput[Final Verified Response]
    Synthesizer --> FinalOutput
```

---

## ⚙️ Core 3-Stage Pipeline Breakdown

### 1. Intelligent Triage (`TriageAgent`)
*   **Role:** Acts as a lightweight front-door classifier to save compute and tokens.
*   **Fast-Path Heuristics:** Queries consisting of basic greetings or short conversational triggers (`hello`, `hi`, `thanks`, `ping`, etc.) skip the multi-agent council.
*   **LLM Triage:** Non-keyword queries are classified via a fast LLM pass into `SIMPLE` or `COMPLEX`. Complex tasks trigger full council generation.

### 2. Parallel Expert Generation (`CouncilSwarm`)
Instead of spawning identical homogeneous agents, `CouncilSwarm` spawns 3 explicitly heterogeneous specialized roles concurrently using `asyncio.gather`:

1.  **The Executor:** Executes the task directly using standard, domain-rigorous instructions.
2.  **The Skeptic:** Instructed to actively search for edge cases, hallucination risks, unstated assumptions, and potential failure modes.
3.  **The Strategist / Retriever:** Formulates a step-by-step logical execution plan, verification schema, and data retrieval outline without jumping directly to unverified conclusions.

#### 🔀 Role Heterogeneity & Strength-Based Model Selection Matrix

To maximize multi-agent synergy, model selection is aligned strictly with each model's architectural strengths:

| Council Role | Primary Architectural Strength | Default Selected Model | Environment Variable Override |
| :--- | :--- | :--- | :--- |
| **Executor** | High-precision instruction following, function calling, tool execution. | `qwen2.5:3b` | `EXECUTOR_MODEL` |
| **Skeptic** | Adversarial validation, synthetic logic checks, edge-case auditing. | `phi4-mini:latest` | `SKEPTIC_MODEL` |
| **Strategist / Retriever** | Chain-of-Thought (CoT) long-horizon planning & schema decomposition. | `deepseek-r1:1.5b` *(or `qwen2.5:3b`)* | `STRATEGIST_MODEL` |
| **Synthesizer** | Multi-perspective arbitration & complex structured resolution. | `qwen2.5:3b` | `SYNTHESIZER_MODEL` |
| **Triage Agent** | Ultra-low latency query classification (`SIMPLE` vs `COMPLEX`). | `phi4-mini:latest` | `TRIAGE_MODEL` |

### 3. Structured Synthesis (`Synthesizer`)
*   **Replaces Homogeneous Cosine Consensus:** Older V1 frameworks computed embedding centroids via `nomic-embed-text`. V2 replaces this with structured LLM reasoning.
*   **Arbitration:** Takes the complete output reports from Executor, Skeptic, and Strategist, evaluates points of agreement/disagreement, resolves Skeptic edge cases, follows the Strategist plan, and outputs one final, highly-verified response.

---

## 📊 Telemetry & Metric Integration

Wired directly into `TelemetryObserver` and `AsynchronousAgentBus` within `V2/run_council_evaluation.py`:

*   **Agent Stability Index (ASI):**
    $$\text{ASI} = 0.35 \times S_{\text{semantic}} + 0.35 \times S_{\text{contextual}} + 0.30 \times S_{\text{behavioral}}$$
*   **Swarm Convergence Rate (SCR):** Ratio of council runs that successfully reach non-drifted consensus synthesis.
*   **Cascade Failure Ratio (CFR):** Proportion of multi-agent packet transmissions quarantined by `AgentBus` interceptors.

---

## 🚀 File Map

*   [`V2/council.py`](file:///c:/Users/P/Documents/slmdrift/V2/council.py): Core implementations of `TriageAgent`, `CouncilSwarm`, `Synthesizer`, and `CouncilPipeline`.
*   [`V2/run_council_evaluation.py`](file:///c:/Users/P/Documents/slmdrift/V2/run_council_evaluation.py): Evaluation suite connecting V2 Council Mode to `AgentBus` and `TelemetryObserver`.
*   [`tests/test_v2_council.py`](file:///c:/Users/P/Documents/slmdrift/tests/test_v2_council.py): Unit test suite for V2 pipeline verification.
