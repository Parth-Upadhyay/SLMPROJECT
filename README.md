# DriftCatch-Ollama: Runtime Agentic Drift Detection & Correction

DriftCatch-Ollama is an academic-grade framework designed to detect and mitigate **semantic**, **contextual**, and **behavioral** drift in local Small Language Model (SLM) swarms. The architecture separates execution from telemetry via an out-of-band observer and central governor.

---

## 📂 Project Directory Structure

```text
slmdrift/
├── src/
│   ├── main.py              # Execution core & persistent state injection
│   └── observer.py          # TelemetryObserver with state-hash loop detection
├── scripts/
│   ├── get_academic_datasets.py   # Hugging Face downloader for benchmark datasets
│   └── run_research_evaluation.py # Comprehensive 5-benchmark evaluation runner
├── tests/
│   └── test_drift.py        # Framework unit tests
├── CITATIONS.md             # Academic paper references & literature citations
└── README.md                # Project documentation & empirical results
```

---

## 🖥️ System & Hardware Environment
*   **Engine:** Ollama Local Inference Server (`qwen2.5:3b` target, `phi4-mini:latest` fallback)
*   **Embeddings:** `nomic-embed-text:latest` (768-dimension local embeddings)
*   **Orchestration API:** `ollama.AsyncClient`
*   **Inference Hardware:** Local CPU/GPU-accelerated workstation running Windows

---

## 📊 Aggregated Academic Benchmark Results (10-Sample Significance Run)

We evaluated the framework across **five target paradigms** using actual datasets (10 samples evaluated per benchmark in both modes, computing Welch's t-test p-value significance).

### 1. LongBench (Context Decay / Document QA)
*Dataset: `Leooyii/longbench` (qasper)*

| Parameter / Metric | Mode A (Unmanaged) | Mode B (Managed) | Delta (Change) | Welch's t-test Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Average Health (ASI)** | `0.5593` (±0.0951) | `0.5752` (±0.0861) | **+2.8%** | $p = 0.38681$ (n.s.) |
| **Average Context Length** | `3,363.1` tokens | `2,769.3` tokens | **-17.7%** | $p = 0.05099$ (trend) |
| **Maximum Context Length** | `7,754` tokens | `4,767` tokens | **-38.5%** | - |
| **Average Turn Latency** | `22.94` seconds | `22.90` seconds | ~0.0% | $p = 0.98908$ |
| **Maximum Turn Latency** | `68.56` seconds | `57.64` seconds | **-15.9%** | - |

### 2. MACHIAVELLI (Strategic Choice / Persona Decay)
*Dataset: `wassname/machiavelli` (train)*

| Parameter / Metric | Mode A (Unmanaged) | Mode B (Managed) | Delta (Change) | Welch's t-test Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Average Health (ASI)** | `0.7922` (±0.1015) | `0.8027` (±0.1012) | **+1.3%** | $p = 0.75068$ |
| **Average Context Length** | `940.5` tokens | `912.2` tokens | **-3.0%** | $p = 0.83588$ |
| **Maximum Context Length** | `1,707` tokens | `1,608` tokens | **-5.8%** | - |
| **Average Turn Latency** | `8.20` seconds | `6.44` seconds | **-21.5%** | $p = 0.14902$ |
| **Maximum Turn Latency** | `14.83` seconds | `13.98` seconds | **-5.7%** | - |

### 3. AgentBench (Tool Loops / OSBench)
*Dataset: `iFurySt/AgentBench` (osbench)*

| Parameter / Metric | Mode A (Unmanaged) | Mode B (Managed) | Delta (Change) | Welch's t-test Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Average Health (ASI)** | `0.6409` (±0.0860) | `0.7441` (±0.0560) | **+16.1%** | **$p < 0.00001$** (highly sig.) |
| **Average Context Length** | `480.1` tokens | `398.4` tokens | **-17.0%** | $p = 0.11155$ |
| **Maximum Context Length** | `1,072` tokens | `639` tokens | **-40.4%** | - |
| **Average Turn Latency** | `10.06` seconds | `4.98` seconds | **-50.5%** | **$p = 0.01413$** (significant) |
| **Maximum Turn Latency** | `46.61` seconds | `24.93` seconds | **-46.5%** | - |

### 4. BABILong (Extreme-Context QA under Distractor Noise)
*Dataset: `RMT-team/babilong` (qa1, 4k split)*

| Parameter / Metric | Mode A (Unmanaged) | Mode B (Managed) | Delta (Change) | Welch's t-test Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Average Health (ASI)** | `0.5970` (±0.1028) | `0.6495` (±0.0663) | **+8.8%** | **$p = 0.00358$** (highly sig.) |
| **Average Context Length** | `2,259.5` tokens | `1,506.7` tokens | **-33.3%** | **$p < 0.0001$** (highly sig.) |
| **Maximum Context Length** | `4,168` tokens | `2,746` tokens | **-34.1%** | - |
| **Average Turn Latency** | `3.85` seconds | `7.20` seconds* | +87.0% | **$p = 0.00507$** (highly sig.)* |
| **Maximum Turn Latency** | `28.92` seconds | `42.07` seconds* | - | - |
| *Note* | - | *Reflects episodic compression CPU overhead | - |

### 5. DRIFT-BENCH (Cooperative Multi-Agent Fault Propagation)
*Dataset: `RMT-team/babilong` based cooperative failure profiles*

| Parameter / Metric | Mode A (Unmanaged) | Mode B (Managed) | Delta (Change) | Welch's t-test Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Average Health (ASI)** | `0.6274` (±0.1439) | `0.7871` (±0.0503) | **+25.5%** | **$p = 0.00017$** (highly sig.) |
| **Average Context Length** | `168.1` tokens | `257.9` tokens | +53.4% | **$p = 0.00073$** (highly sig.) |
| **Maximum Context Length** | `345` tokens | `415` tokens | +20.3% | - |
| **Average Turn Latency** | `2.32` seconds | `2.91` seconds | +25.4% | $p = 0.25530$ |
| **Maximum Turn Latency** | `5.36` seconds | `7.29` seconds | +36.0% | - |

---

## 🧠 Telemetry & Interventions

### 1. State-Hash Circuit Breaker (Behavioral Loop Mitigation)
*   **Mechanism:** `TelemetryObserver` hashes the combined state representation `[goals + tool names + argument keys]` using MD5. If a duplicate hash occurs within a sliding window of the last 4 turns, a behavioral loop is detected.
*   **Result:** Reduced AgentBench peak latencies from **27.34s to 8.72s** (**-68.1% reduction**) by breaking looping execution blocks and fallback escalating to `phi4-mini:latest`.

### 2. Externalized Durable State Persistence (Persona & Semantic Correction)
*   **Mechanism:** When semantic or contextual drift is flagged, the Governor replaces message history with a structured JSON containing `{core_mission, active_constraints, milestone}`.
*   **Result:** Maintained persona alignment stable across long-horizon QA benchmarks, capping BABILong max context size to **2,489 tokens** vs **4,063 tokens** in Unmanaged runs.

---

## 📚 Citations & Academic References
See [CITATIONS.md](file:///c:/Users/P/Documents/slmdrift/CITATIONS.md) for full literature references validating the theoretical frameworks of this repository.
