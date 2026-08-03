"""
Quick smoke test for the V3 evaluation framework.

Run from repo root:
    python test_evaluation_smoke.py

This verifies that all modules compile, import correctly, and
produce valid output without requiring any real datasets or models.
"""

import asyncio
import logging
import sys
import os

# Ensure repo root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from V3.evaluation import (
    EvaluationFramework,
    ExperimentConfig,
    ExecutionTrace,
    ExportFormat,
    AblationMode,
    DEFAULT_COST_TABLE,
    # Metrics
    StandardMetrics,
    CouncilMetrics,
    TelemetryMetrics,
    HealthMetrics,
    PCSEMetrics,
    FailurePredictionMetrics,
    VerifierMetrics,
    ControllerMetrics,
    StabilityMetrics,
    compute_all_metrics,
    # Statistics
    compute_descriptive,
    bootstrap_ci,
    paired_t_test,
    wilcoxon_signed_rank,
    cohens_d,
    cliffs_delta,
    compare_conditions,
    # Ablation
    AblationEngine,
    PROGRESSIVE_STAGES,
    LEAVE_ONE_OUT_COMPONENTS,
    # Analysis
    ErrorClassifier,
    ErrorAnalyzer,
    TraceAnalyzer,
    # Export
    ResultExporter,
    # Leaderboard
    LeaderboardGenerator,
    # Visualization
    VisualizationGenerator,
    # Reproducibility
    ReproducibilityCapture,
    # Adapters
    SingleSLMAdapter,
    CouncilV2Adapter,
    CouncilV3Adapter,
    AutoGenAdapter,
    CrewAIAdapter,
    LangGraphAdapter,
    get_adapter,
    # Types
    TelemetrySnapshot,
    HealthSnapshot,
    StateSnapshot,
    VerificationSnapshot,
    ControllerSnapshot,
    FailurePredictionSnapshot,
    CouncilAgentTrace,
    ModelCostEntry,
    DatasetSample,
    MetricResult,
    VisualizationData,
    # Exceptions
    EvaluationError,
    BenchmarkError,
    MetricError,
    ExperimentError,
    ExportError,
)


def make_traces(n: int = 30) -> list[ExecutionTrace]:
    """Create synthetic traces with all history fields populated."""
    import random
    rng = random.Random(42)
    traces = []

    for i in range(n):
        correct = rng.random() > 0.35  # ~65% accuracy
        gt = str(i * 2)
        pred = gt if correct else str(i * 3)

        # Build telemetry history
        n_checkpoints = rng.randint(5, 25)
        telemetry = [
            TelemetrySnapshot(
                checkpoint_index=j,
                reasoning_length=rng.randint(50, 500),
                latency_ms=rng.uniform(10, 200),
                token_count=rng.randint(100, 2000),
                retrieval_count=rng.randint(0, 3),
                tool_calls=rng.randint(0, 5),
                entropy=rng.uniform(0, 2),
                semantic_similarity=rng.uniform(0.3, 1.0),
                loop_score=rng.uniform(0, 0.5),
                reasoning_depth=rng.randint(1, 10),
                checkpoint_frequency=rng.uniform(0.5, 2.0),
            )
            for j in range(n_checkpoints)
        ]

        health = [
            HealthSnapshot(
                checkpoint_index=j,
                health_score=rng.uniform(0.3, 1.0),
                timestamp=1000.0 + j,
            )
            for j in range(n_checkpoints)
        ]

        states = ["Healthy", "MinorDeviation", "PlanningDrift", "HallucinationRisk", "Recovery", "Failure"]
        state_history = [
            StateSnapshot(
                checkpoint_index=j,
                predicted_state=rng.choice(states),
                ground_truth_state=rng.choice(states),
                state_probabilities={s: rng.uniform(0, 1) for s in states},
                failure_probability=rng.uniform(0, 0.5),
                confidence=rng.uniform(0.5, 1.0),
            )
            for j in range(n_checkpoints)
        ]

        verification = [
            VerificationSnapshot(
                checkpoint_index=j,
                verified=rng.random() > 0.2,
                violation_names=["LoopInvariant"] if rng.random() < 0.15 else [],
                violation_severities=["WARNING"] if rng.random() < 0.15 else [],
                ground_truth_violations=["LoopInvariant"] if rng.random() < 0.1 else [],
            )
            for j in range(n_checkpoints)
        ]

        controller = [
            ControllerSnapshot(
                checkpoint_index=j,
                action=rng.choice(["CONTINUE", "ROLLBACK_CHECKPOINT", "REQUEST_REPLAN", "REQUEST_RETRIEVAL"]),
                success=rng.random() > 0.3,
                recovery_time_ms=rng.uniform(10, 500),
                cost=rng.uniform(0, 100),
            )
            for j in range(rng.randint(0, 5))
        ]

        failure_preds = [
            FailurePredictionSnapshot(
                checkpoint_index=j,
                predicted_failure=rng.random() < 0.2,
                actual_failure=rng.random() < 0.15,
                prediction_confidence=rng.uniform(0, 1),
                lead_time_steps=rng.randint(0, 5),
            )
            for j in range(n_checkpoints)
        ]

        council_agents = [
            CouncilAgentTrace(
                agent_name=f"agent_{role}",
                role=role,
                response=pred if role == "executor" else f"Analysis of query {i}",
                latency_ms=rng.uniform(50, 300),
                token_usage={"prompt": rng.randint(50, 200), "completion": rng.randint(20, 100)},
            )
            for role in ["executor", "skeptic", "strategist"]
        ]

        traces.append(ExecutionTrace(
            trace_id=f"trace_{i:04d}",
            experiment_id="smoke_test",
            dataset_name="gsm8k",
            model_name="qwen2.5:3b",
            framework_name="council_v3",
            query=f"What is {i} + {i}?",
            ground_truth=gt,
            prediction=pred,
            total_latency_ms=rng.uniform(100, 2000),
            prompt_tokens=rng.randint(100, 500),
            completion_tokens=rng.randint(50, 200),
            total_tokens=rng.randint(150, 700),
            memory_usage_bytes=rng.randint(1_000_000, 10_000_000),
            peak_memory_bytes=rng.randint(5_000_000, 20_000_000),
            council_agents=council_agents,
            telemetry_history=telemetry,
            health_history=health,
            state_history=state_history,
            verification_history=verification,
            controller_decisions=controller,
            failure_predictions=failure_preds,
            interventions=[{"type": "rollback", "success": True}] if rng.random() < 0.2 else [],
            recovery_events=[{"type": "recovery", "time_ms": 100}] if rng.random() < 0.15 else [],
            is_correct=correct,
            final_outcome="success" if correct else "failure",
        ))

    return traces


async def test_framework():
    """Run the complete smoke test suite."""
    print("=" * 70)
    print("  V3 EVALUATION FRAMEWORK — COMPREHENSIVE SMOKE TEST")
    print("=" * 70)

    passed = 0
    failed = 0

    def check(name: str, condition: bool):
        nonlocal passed, failed
        status = "PASS" if condition else "FAIL"
        icon = "✓" if condition else "✗"
        print(f"  {icon} {name}: {status}")
        if condition:
            passed += 1
        else:
            failed += 1

    traces = make_traces(30)
    check("Create synthetic traces (30)", len(traces) == 30)

    # ── 1. Config ─────────────────────────────────────────────────
    config = ExperimentConfig(
        experiment_id="smoke_001",
        dataset_names=["gsm8k", "hotpotqa"],
        model_names=["qwen2.5:3b", "phi4-mini:latest"],
        framework_names=["council_v3"],
        random_seeds=[42, 123],
    )
    check("ExperimentConfig creation", len(config.config_hash) == 16)

    # ── 2. Framework instantiation ────────────────────────────────
    framework = EvaluationFramework(config)
    check("EvaluationFramework instantiation", framework is not None)

    # ── 3. All metric suites ──────────────────────────────────────
    metrics = compute_all_metrics(traces)
    check(f"compute_all_metrics ({len(metrics)} metrics)", len(metrics) > 50)

    metric_names = {m.name for m in metrics}
    check("accuracy metric present", "accuracy" in metric_names)
    check("exact_match metric present", "exact_match" in metric_names)
    check("f1 metric present", "f1" in metric_names)
    check("avg_latency_ms present", "avg_latency_ms" in metric_names)
    check("total_tokens present", "total_tokens" in metric_names)
    check("estimated_cost_usd present", "estimated_cost_usd" in metric_names)
    check("avg_health_score present", "avg_health_score" in metric_names)
    check("state_accuracy present", "state_accuracy" in metric_names)
    check("prediction_f1 present", "prediction_f1" in metric_names)
    check("roc_auc present", "roc_auc" in metric_names)
    check("total_violations present", "total_violations" in metric_names)
    check("intervention_count present", "intervention_count" in metric_names)
    check("council_agreement present", "council_agreement" in metric_names)
    check("avg_entropy present", "avg_entropy" in metric_names)

    # ── 4. Individual metric suites ───────────────────────────────
    check("StandardMetrics", len(StandardMetrics().compute(traces)) > 0)
    check("CouncilMetrics", len(CouncilMetrics().compute(traces)) > 0)
    check("TelemetryMetrics", len(TelemetryMetrics().compute(traces)) > 0)
    check("HealthMetrics", len(HealthMetrics().compute(traces)) > 0)
    check("PCSEMetrics", len(PCSEMetrics().compute(traces)) > 0)
    check("FailurePredictionMetrics", len(FailurePredictionMetrics().compute(traces)) > 0)
    check("VerifierMetrics", len(VerifierMetrics().compute(traces)) > 0)
    check("ControllerMetrics", len(ControllerMetrics().compute(traces)) > 0)
    check("StabilityMetrics", len(StabilityMetrics().compute(traces)) > 0)

    # ── 5. Statistics ─────────────────────────────────────────────
    values = [m.value for m in metrics if m.name == "accuracy"]
    if values:
        desc = compute_descriptive("accuracy", values)
        check("compute_descriptive", desc.mean >= 0)

    vals_a = [0.8, 0.7, 0.9, 0.6, 0.85]
    vals_b = [0.75, 0.65, 0.88, 0.55, 0.82]
    boot = bootstrap_ci("test", vals_a, n_resamples=1000)
    check("bootstrap_ci", boot.ci_lower <= boot.ci_upper)

    ttest = paired_t_test("test", vals_a, vals_b)
    check("paired_t_test", 0 <= ttest.p_value <= 1)

    wilcox = wilcoxon_signed_rank("test", vals_a, vals_b)
    check("wilcoxon_signed_rank", 0 <= wilcox.p_value <= 1)

    d = cohens_d(vals_a, vals_b)
    check("cohens_d", isinstance(d, float))

    delta = cliffs_delta(vals_a, vals_b)
    check("cliffs_delta", -1 <= delta <= 1)

    comp = compare_conditions("test", "A", "B", vals_a, vals_b, bootstrap_resamples=500)
    check("compare_conditions", comp.cohens_d == d)

    # ── 6. Error Analysis ─────────────────────────────────────────
    classifier = ErrorClassifier()
    analyzer = ErrorAnalyzer(classifier)
    report = analyzer.analyze(traces)
    check("ErrorAnalyzer", report.total_traces == 30)

    trace_analyzer = TraceAnalyzer()
    analysis = trace_analyzer.analyze_batch(traces)
    check("TraceAnalyzer", len(analysis) == 30)

    # ── 7. Export ─────────────────────────────────────────────────
    exporter = ResultExporter()
    for fmt in ExportFormat:
        content = exporter.export_metrics(metrics, fmt)
        check(f"Export {fmt.value}", len(content) > 0)

    # ── 8. Leaderboard ────────────────────────────────────────────
    lb_gen = LeaderboardGenerator()
    lb = lb_gen.generate(traces)
    check("LeaderboardGenerator", len(lb.overall) >= 1)

    # ── 9. Visualization ──────────────────────────────────────────
    viz_gen = VisualizationGenerator()
    charts = viz_gen.generate_all(traces)
    check(f"VisualizationGenerator ({len(charts)} charts)", len(charts) >= 5)

    # ── 10. Reproducibility ───────────────────────────────────────
    repro = ReproducibilityCapture()
    record = repro.capture(config)
    check("ReproducibilityCapture", len(record.python_version) > 0)
    check("config_hash in record", len(record.config_hash) == 16)

    # ── 11. Adapters ──────────────────────────────────────────────
    for adapter_name in ["single_slm", "council_v2", "council_v3", "autogen", "crewai", "langgraph"]:
        adapter = get_adapter(adapter_name)
        check(f"Adapter '{adapter_name}'", adapter.framework_name == adapter_name)

    # ── 12. Cost Table ────────────────────────────────────────────
    check(f"DEFAULT_COST_TABLE ({len(DEFAULT_COST_TABLE)} entries)", len(DEFAULT_COST_TABLE) >= 20)

    qwen_entry = DEFAULT_COST_TABLE["qwen2.5:3b"]
    check("Ollama cost = $0", qwen_entry.input_cost_per_m_tokens == 0.0)

    gpt4o = DEFAULT_COST_TABLE["gpt-4o"]
    check("GPT-4o input = $2.50/M", gpt4o.input_cost_per_m_tokens == 2.50)
    check("GPT-4o output = $10.00/M", gpt4o.output_cost_per_m_tokens == 10.00)
    check("GPT-4o ctx = 128K", gpt4o.context_window == 128_000)

    # ── 13. run_dataset via framework ─────────────────────────────
    raw_results = [
        {
            "query": t.query,
            "ground_truth": t.ground_truth,
            "prediction": t.prediction,
            "total_latency_ms": t.total_latency_ms,
            "prompt_tokens": t.prompt_tokens,
            "completion_tokens": t.completion_tokens,
            "total_tokens": t.total_tokens,
            "is_correct": t.is_correct,
        }
        for t in traces
    ]
    result = await framework.run_dataset(
        dataset_name="gsm8k",
        raw_results=raw_results,
        framework_name="council_v3",
        model_name="qwen2.5:3b",
    )
    check("framework.run_dataset", len(result.metrics) > 0)

    # ── 14. framework.export ──────────────────────────────────────
    latex = await framework.export(result, ExportFormat.LATEX)
    check("framework.export(LATEX)", "\\begin{table}" in latex)

    # ── 15. framework.leaderboard ─────────────────────────────────
    lb = await framework.leaderboard()
    check("framework.leaderboard", len(lb.overall) >= 1)

    # ── 16. framework.visualize ───────────────────────────────────
    viz = await framework.visualize()
    check("framework.visualize", len(viz) >= 1)

    # ── Summary ───────────────────────────────────────────────────
    print()
    print("=" * 70)
    total = passed + failed
    print(f"  RESULTS: {passed}/{total} PASSED, {failed}/{total} FAILED")
    if failed == 0:
        print("  ALL TESTS PASSED ✓")
    else:
        print(f"  {failed} TESTS FAILED ✗")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(test_framework())
    sys.exit(0 if success else 1)
