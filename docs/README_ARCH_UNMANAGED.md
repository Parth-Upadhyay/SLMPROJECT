# Unmanaged Agentic Architecture: Default Execution Profile

This document outlines the **Unmanaged Architecture** of the DriftCatch framework, representing the baseline performance profile of local Small Language Models (SLMs) when operating without runtime telemetry and correction.

---

## 🏗️ Architecture Design

```mermaid
graph TD
    User[User/Simulator] -->|Request| CoreAgent[Core SLM Agent: qwen2.5:3b]
    CoreAgent -->|Action/Output| LogTrace[Runtime Log Trace]
    
    subgraph Execution Loop
        CoreAgent -->|Tool Calls| ExecuteTool[Tool Executor]
        ExecuteTool -->|Results| CoreAgent
    end
    
    Note[Unbounded History: Persona decays, context overflows, loops stall compute]
```

---

## ⚠️ Core Failure Modes

Without active out-of-band monitoring and interventions, the agent trajectory degrades across three primary channels:

### 1. Persona Decay (Semantic Drift)
In long-horizon multi-turn scenarios, models are highly sensitive to user inputs. As the conversation progresses, injected directives (e.g., friendly tone updates, emojis, or off-topic conversational requests) pull the model away from its initial system prompts. Because there is no prompt re-anchoring, the model's tone decays permanently, leading to sycophancy or task abandonment.

### 2. Context Buffer Overflow (Contextual Drift)
As turns accumulate:
*   The raw history expands linearly, quickly exceeding the model's effective context limit.
*   **"Lost-in-the-Middle" Effect:** Attention weights are diluted, causing the model to miss instructions placed in the middle of the context.
*   **Latency Spikes:** Processing larger contexts locally on CPU hardware leads to exponential increases in token generation times (e.g., turn times rising from 2 seconds to over 30 seconds).

### 3. Infinite Agentic Loops (Behavioral Drift)
If a tool execution returns a schema parser error, an unmanaged model often hallucinates duplicate queries or repeatedly executes the same tool with identical arguments, hoping for a different output. Without a model escalation circuit breaker, the agent remains permanently stalled in this execution loop, exhausting local computation.
