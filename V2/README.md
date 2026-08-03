# V2 Council Mode Consensus Framework

Welcome to **V2 Council Mode Consensus**, a state-of-the-art multi-agent architecture replacing simple homogeneous embedding consensus with heterogeneous role-based consensus, model heterogeneity, intelligent triage, and structured LLM synthesis.

## 📖 Quick Links

*   [**Architecture Specification**](file:///c:/Users/P/Documents/slmdrift/V2/ARCHITECTURE.md): Detailed 3-stage pipeline design, Mermaid sequence diagrams, model heterogeneity, and telemetry integration.
*   [**Council Module**](file:///c:/Users/P/Documents/slmdrift/V2/council.py): `TriageAgent`, `CouncilSwarm`, `Synthesizer`, and `CouncilPipeline` implementations.
*   [**Evaluation Runner**](file:///c:/Users/P/Documents/slmdrift/V2/run_council_evaluation.py): Benchmark execution script wired to `AgentBus` and `TelemetryObserver`.

## ⚡ Quick Start

```bash
# Run unit test suite
python -m unittest tests/test_v2_council.py

# Run V2 Council Mode evaluation suite
python V2/run_council_evaluation.py --samples 2
```
