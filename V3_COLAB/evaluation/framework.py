"""
Evaluation Framework — Top-Level Orchestrator
===============================================

``EvaluationFramework`` is the single public entry point.
It wires together datasets, adapters, metrics, statistics, ablation,
analysis, export, leaderboard, visualization, and reproducibility
modules via constructor-based dependency injection.

No globals.  No singletons.  Everything injectable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.ablation import AblationEngine, AblationResult
from V3_COLAB.evaluation.adapters import BaseAdapter, get_adapter
from V3_COLAB.evaluation.analysis import ErrorAnalyzer, ErrorAnalysisReport, TraceAnalyzer
from V3_COLAB.evaluation.datasets import BenchmarkDataset, get_dataset
from V3_COLAB.evaluation.exceptions import (
    BenchmarkError,
    EvaluationError,
    ExperimentError,
    ExportError,
)
from V3_COLAB.evaluation.export import ResultExporter
from V3_COLAB.evaluation.leaderboard import Leaderboard, LeaderboardGenerator
from V3_COLAB.evaluation.metrics import ALL_METRIC_SUITES, compute_all_metrics
from V3_COLAB.evaluation.reproducibility import ReproducibilityCapture, ReproducibilityRecord
from V3_COLAB.evaluation.statistics import (
    DescriptiveStats,
    aggregate_across_seeds,
    compare_conditions,
)
from V3_COLAB.evaluation.types import (
    AblationMode,
    ExperimentConfig,
    ExperimentResult,
    ExecutionTrace,
    ExportFormat,
    MetricResult,
    MetricSuite,
    ModelCostEntry,
    VisualizationData,
)
from V3_COLAB.evaluation.visualization import VisualizationGenerator

logger = logging.getLogger("EvaluationFramework")


class EvaluationFramework:
    """Research-grade evaluation framework for heterogeneous SLM multi-agent
    council architectures.

    This is the **only** public API.  Construct it with the desired
    configuration and injected dependencies, then call the async methods.

    Parameters
    ----------
    config : ExperimentConfig
        Complete experiment specification.
    metric_suites : list[MetricSuite], optional
        Metric suites to run.  Defaults to all built-in suites.
    datasets : dict[str, BenchmarkDataset], optional
        Pre-instantiated dataset adapters.
    adapters : dict[str, BaseAdapter], optional
        Pre-instantiated framework adapters.
    exporter : ResultExporter, optional
        Result exporter instance.
    leaderboard_generator : LeaderboardGenerator, optional
        Leaderboard generator instance.
    visualization_generator : VisualizationGenerator, optional
        Visualization data generator instance.
    ablation_engine : AblationEngine, optional
        Ablation study engine instance.
    error_analyzer : ErrorAnalyzer, optional
        Error analysis instance.
    trace_analyzer : TraceAnalyzer, optional
        Trace-level analysis instance.
    reproducibility : ReproducibilityCapture, optional
        Reproducibility metadata capturer.

    Examples
    --------
    >>> config = ExperimentConfig(
    ...     experiment_id="exp_001",
    ...     dataset_names=["gsm8k", "hotpotqa"],
    ...     model_names=["qwen2.5:3b"],
    ...     framework_names=["council_v3"],
    ...     random_seeds=[42, 123, 456],
    ... )
    >>> framework = EvaluationFramework(config)
    >>> result = await framework.run_dataset(
    ...     dataset_name="gsm8k",
    ...     raw_results=my_raw_results,
    ...     framework_name="council_v3",
    ...     model_name="qwen2.5:3b",
    ... )
    """

    def __init__(
        self,
        config: ExperimentConfig,
        metric_suites: Sequence[MetricSuite] | None = None,
        datasets: Dict[str, BenchmarkDataset] | None = None,
        adapters: Dict[str, BaseAdapter] | None = None,
        exporter: ResultExporter | None = None,
        leaderboard_generator: LeaderboardGenerator | None = None,
        visualization_generator: VisualizationGenerator | None = None,
        ablation_engine: AblationEngine | None = None,
        error_analyzer: ErrorAnalyzer | None = None,
        trace_analyzer: TraceAnalyzer | None = None,
        reproducibility: ReproducibilityCapture | None = None,
    ) -> None:
        self._config = config
        self._metric_suites = list(metric_suites) if metric_suites else list(ALL_METRIC_SUITES)
        self._datasets = datasets or {}
        self._adapters = adapters or {}
        self._exporter = exporter or ResultExporter()
        self._leaderboard_gen = leaderboard_generator or LeaderboardGenerator()
        self._viz_gen = visualization_generator or VisualizationGenerator()
        self._ablation = ablation_engine or AblationEngine()
        self._error_analyzer = error_analyzer or ErrorAnalyzer()
        self._trace_analyzer = trace_analyzer or TraceAnalyzer()
        self._repro = reproducibility or ReproducibilityCapture()

        # Accumulated results
        self._all_traces: List[ExecutionTrace] = []
        self._all_metrics: List[MetricResult] = []
        self._per_dataset_metrics: Dict[str, List[MetricResult]] = {}
        self._per_model_metrics: Dict[str, List[MetricResult]] = {}

        logger.info(
            "EvaluationFramework initialized: experiment_id=%s, config_hash=%s",
            config.experiment_id,
            config.config_hash,
        )

    # ================================================================
    # PUBLIC API
    # ================================================================

    async def run_dataset(
        self,
        dataset_name: str,
        raw_results: List[Dict[str, Any]],
        framework_name: str,
        model_name: str,
    ) -> ExperimentResult:
        """Evaluate a single dataset from raw execution results.

        Parameters
        ----------
        dataset_name : str
            Name of the benchmark dataset (e.g. ``"gsm8k"``).
        raw_results : list[dict]
            Raw execution outputs from the framework.
        framework_name : str
            Name of the framework that produced the results.
        model_name : str
            Name of the model that was evaluated.

        Returns
        -------
        ExperimentResult
            Complete evaluation results including metrics, statistics,
            error analysis, and reproducibility metadata.
        """
        logger.info("run_dataset: dataset=%s, framework=%s, model=%s", dataset_name, framework_name, model_name)

        adapter = self._get_adapter(framework_name)
        traces = adapter.extract_traces(
            raw_results=raw_results,
            dataset_name=dataset_name,
            model_name=model_name,
            experiment_id=self._config.experiment_id,
        )

        metrics = compute_all_metrics(traces, self._metric_suites)

        self._all_traces.extend(traces)
        self._all_metrics.extend(metrics)
        self._per_dataset_metrics.setdefault(dataset_name, []).extend(metrics)
        self._per_model_metrics.setdefault(model_name, []).extend(metrics)

        error_report = self._error_analyzer.analyze(traces)
        repro = self._repro.capture(self._config)

        return ExperimentResult(
            experiment_id=self._config.experiment_id,
            config=self._config,
            traces=traces,
            metrics=metrics,
            per_dataset_metrics={dataset_name: metrics},
            per_model_metrics={model_name: metrics},
            error_analysis=asdict(error_report),
            reproducibility=repro.to_dict(),
        )

    async def run_model(
        self,
        model_name: str,
        per_dataset_results: Dict[str, List[Dict[str, Any]]],
        framework_name: str,
    ) -> ExperimentResult:
        """Evaluate a single model across multiple datasets.

        Parameters
        ----------
        model_name : str
            Name of the model.
        per_dataset_results : dict[str, list[dict]]
            Map from dataset name → raw results.
        framework_name : str
            Framework that produced the results.

        Returns
        -------
        ExperimentResult
        """
        logger.info("run_model: model=%s, datasets=%d", model_name, len(per_dataset_results))

        all_traces: List[ExecutionTrace] = []
        all_metrics: List[MetricResult] = []
        per_ds: Dict[str, List[MetricResult]] = {}

        tasks = [
            self.run_dataset(ds_name, raw, framework_name, model_name)
            for ds_name, raw in per_dataset_results.items()
        ]

        if self._config.parallel_workers > 1:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            results = []
            for task in tasks:
                results.append(await task)

        for r in results:
            if isinstance(r, Exception):
                logger.error("Dataset evaluation failed: %s", r)
                continue
            all_traces.extend(r.traces)
            all_metrics.extend(r.metrics)
            for ds_name, ds_metrics in r.per_dataset_metrics.items():
                per_ds.setdefault(ds_name, []).extend(ds_metrics)

        repro = self._repro.capture(self._config)

        return ExperimentResult(
            experiment_id=self._config.experiment_id,
            config=self._config,
            traces=all_traces,
            metrics=all_metrics,
            per_dataset_metrics=per_ds,
            per_model_metrics={model_name: all_metrics},
            reproducibility=repro.to_dict(),
        )

    async def run_ablation(
        self,
        traces: Sequence[ExecutionTrace],
        mode: AblationMode | None = None,
        stages: Sequence[str] | None = None,
        components: Sequence[str] | None = None,
        estimator_names: Sequence[str] | None = None,
    ) -> AblationResult:
        """Run an ablation study over pre-computed traces.

        Parameters
        ----------
        traces : Sequence[ExecutionTrace]
            All traces (each must have ``ablation_label`` set).
        mode : AblationMode, optional
            Ablation mode.  Defaults to config ablation_mode.
        stages : Sequence[str], optional
            Progressive stage labels.
        components : Sequence[str], optional
            Leave-one-out component labels.
        estimator_names : Sequence[str], optional
            Estimator comparison labels.

        Returns
        -------
        AblationResult
        """
        ablation_mode = mode or self._config.ablation_mode or AblationMode.PROGRESSIVE
        logger.info("run_ablation: mode=%s, n_traces=%d", ablation_mode.value, len(traces))

        if ablation_mode == AblationMode.PROGRESSIVE:
            return self._ablation.run_progressive(traces, stages)
        elif ablation_mode == AblationMode.LEAVE_ONE_OUT:
            return self._ablation.run_leave_one_out(traces, components)
        elif ablation_mode == AblationMode.ESTIMATOR:
            return self._ablation.run_estimator(traces, estimator_names)
        else:
            raise ExperimentError(f"Unknown ablation mode: {ablation_mode}")

    async def export(
        self,
        result: ExperimentResult,
        fmt: ExportFormat = ExportFormat.JSON,
        output_path: str | Path | None = None,
    ) -> str:
        """Export evaluation results to a file or string.

        Parameters
        ----------
        result : ExperimentResult
            The results to export.
        fmt : ExportFormat
            Output format.
        output_path : str | Path, optional
            File path to write.  If ``None``, returns the string.

        Returns
        -------
        str
            The exported content.
        """
        logger.info("export: format=%s, output=%s", fmt.value, output_path)

        content = self._exporter.export_metrics(result.metrics, fmt)

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            logger.info("Results written to %s.", path)

        return content

    async def export_ablation(
        self,
        ablation_result: AblationResult,
        fmt: ExportFormat = ExportFormat.LATEX,
        output_path: str | Path | None = None,
    ) -> str:
        """Export ablation contribution table.

        Parameters
        ----------
        ablation_result : AblationResult
            The ablation results containing contribution rows.
        fmt : ExportFormat
            Output format.
        output_path : str | Path, optional
            File path to write.

        Returns
        -------
        str
            The exported content.
        """
        content = self._exporter.export_contribution_table(
            ablation_result.contributions, fmt,
        )

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            logger.info("Ablation table written to %s.", path)

        return content

    async def leaderboard(
        self,
        traces: Sequence[ExecutionTrace] | None = None,
    ) -> Leaderboard:
        """Generate the evaluation leaderboard.

        Parameters
        ----------
        traces : Sequence[ExecutionTrace], optional
            Traces to rank.  Defaults to all accumulated traces.

        Returns
        -------
        Leaderboard
        """
        active_traces = list(traces) if traces else self._all_traces
        logger.info("leaderboard: n_traces=%d", len(active_traces))
        return self._leaderboard_gen.generate(active_traces)

    async def visualize(
        self,
        traces: Sequence[ExecutionTrace] | None = None,
    ) -> List[VisualizationData]:
        """Generate all structured visualization data.

        Parameters
        ----------
        traces : Sequence[ExecutionTrace], optional
            Traces to visualize.  Defaults to all accumulated traces.

        Returns
        -------
        List[VisualizationData]
        """
        active_traces = list(traces) if traces else self._all_traces
        return self._viz_gen.generate_all(active_traces)

    # ================================================================
    # INTERNAL HELPERS
    # ================================================================

    def _get_adapter(self, framework_name: str) -> BaseAdapter:
        """Get or create a framework adapter."""
        if framework_name in self._adapters:
            return self._adapters[framework_name]
        adapter = get_adapter(framework_name)
        self._adapters[framework_name] = adapter
        return adapter

    def _get_dataset(self, dataset_name: str) -> BenchmarkDataset:
        """Get or create a dataset adapter."""
        if dataset_name in self._datasets:
            return self._datasets[dataset_name]
        dataset = get_dataset(dataset_name)
        self._datasets[dataset_name] = dataset
        return dataset
