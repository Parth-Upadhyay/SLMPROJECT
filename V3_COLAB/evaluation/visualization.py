"""
Visualization Data Generators
===============================

Generates structured visualization data (no plots) for external charting
tools.  Each generator produces a ``VisualizationData`` object that can be
serialised to JSON for consumption by matplotlib, plotly, d3.js, or any
other library.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

from V3_COLAB.evaluation.types import (
    ChartKind,
    ExecutionTrace,
    VisualizationData,
)

logger = logging.getLogger("EvalVisualization")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class VisualizationGenerator:
    """Produces structured chart data from execution traces.

    All methods return ``VisualizationData`` objects — no images or
    interactive windows are created.
    """

    def generate_all(
        self,
        traces: Sequence[ExecutionTrace],
    ) -> List[VisualizationData]:
        """Generate all supported visualization data."""
        results: List[VisualizationData] = []
        generators = [
            self.accuracy_curve,
            self.health_curve,
            self.state_timeline,
            self.roc_curve,
            self.precision_recall_curve,
            self.confusion_matrix,
            self.transition_matrix,
            self.latency_curve,
            self.recovery_curve,
            self.token_usage_curve,
            self.intervention_timeline,
        ]
        for gen in generators:
            try:
                result = gen(traces)
                if result is not None:
                    results.append(result)
            except Exception as exc:
                logger.warning("Visualization generator %s failed: %s", gen.__name__, exc)
        return results

    def accuracy_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Cumulative accuracy over sample index."""
        if not traces:
            return None
        x_values: List[int] = []
        y_values: List[float] = []
        running_correct = 0
        for i, t in enumerate(traces, 1):
            if t.is_correct:
                running_correct += 1
            x_values.append(i)
            y_values.append(running_correct / i)
        return VisualizationData(
            chart_kind=ChartKind.ACCURACY_CURVE,
            title="Cumulative Accuracy",
            x_label="Sample Index",
            y_label="Accuracy",
            x_values=x_values,
            y_values=y_values,
        )

    def health_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Health score over checkpoint index (aggregated across traces)."""
        all_scores: Dict[int, List[float]] = defaultdict(list)
        for t in traces:
            for snap in t.health_history:
                all_scores[snap.checkpoint_index].append(snap.health_score)
        if not all_scores:
            return None
        sorted_indices = sorted(all_scores.keys())
        x_values = sorted_indices
        y_values = [_safe_div(sum(all_scores[i]), len(all_scores[i])) for i in sorted_indices]
        return VisualizationData(
            chart_kind=ChartKind.HEALTH_CURVE,
            title="Average Health Score Over Checkpoints",
            x_label="Checkpoint Index",
            y_label="Health Score",
            x_values=x_values,
            y_values=y_values,
        )

    def state_timeline(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """State transitions over checkpoint indices."""
        if not traces:
            return None
        series_data: Dict[str, List[Any]] = {}
        for t in traces:
            timeline: List[str] = []
            indices: List[int] = []
            for snap in t.state_history:
                timeline.append(snap.predicted_state)
                indices.append(snap.checkpoint_index)
            if timeline:
                series_data[t.trace_id] = [{"index": i, "state": s} for i, s in zip(indices, timeline)]
        if not series_data:
            return None
        return VisualizationData(
            chart_kind=ChartKind.STATE_TIMELINE,
            title="State Transitions Timeline",
            x_label="Checkpoint Index",
            y_label="State",
            series_data=series_data,
        )

    def roc_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """ROC curve from failure prediction data."""
        y_true: List[int] = []
        y_scores: List[float] = []
        for t in traces:
            for fp in t.failure_predictions:
                y_true.append(1 if fp.actual_failure else 0)
                y_scores.append(fp.prediction_confidence)
        if not y_true or sum(y_true) == 0:
            return None

        total_pos = sum(y_true)
        total_neg = len(y_true) - total_pos
        thresholds = sorted(set(y_scores), reverse=True)
        fpr_list: List[float] = [0.0]
        tpr_list: List[float] = [0.0]

        for thresh in thresholds:
            tp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 1)
            fp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 0)
            fpr_list.append(_safe_div(fp, total_neg))
            tpr_list.append(_safe_div(tp, total_pos))

        fpr_list.append(1.0)
        tpr_list.append(1.0)

        return VisualizationData(
            chart_kind=ChartKind.ROC_CURVE,
            title="ROC Curve — Failure Prediction",
            x_label="False Positive Rate",
            y_label="True Positive Rate",
            x_values=fpr_list,
            y_values=tpr_list,
        )

    def precision_recall_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Precision-recall curve from failure prediction data."""
        y_true: List[int] = []
        y_scores: List[float] = []
        for t in traces:
            for fp in t.failure_predictions:
                y_true.append(1 if fp.actual_failure else 0)
                y_scores.append(fp.prediction_confidence)
        if not y_true or sum(y_true) == 0:
            return None

        total_pos = sum(y_true)
        thresholds = sorted(set(y_scores), reverse=True)
        recall_list: List[float] = []
        precision_list: List[float] = []

        for thresh in thresholds:
            tp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 1)
            fp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 0)
            prec = _safe_div(tp, tp + fp)
            rec = _safe_div(tp, total_pos)
            recall_list.append(rec)
            precision_list.append(prec)

        return VisualizationData(
            chart_kind=ChartKind.PRECISION_RECALL_CURVE,
            title="Precision-Recall Curve — Failure Prediction",
            x_label="Recall",
            y_label="Precision",
            x_values=recall_list,
            y_values=precision_list,
        )

    def confusion_matrix(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Confusion matrix from PCSE state predictions."""
        y_true: List[str] = []
        y_pred: List[str] = []
        for t in traces:
            for snap in t.state_history:
                if snap.ground_truth_state:
                    y_true.append(snap.ground_truth_state)
                    y_pred.append(snap.predicted_state)
        if not y_true:
            return None

        labels = sorted(set(y_true) | set(y_pred))
        matrix: List[List[int]] = [[0] * len(labels) for _ in labels]
        label_idx = {l: i for i, l in enumerate(labels)}
        for t, p in zip(y_true, y_pred):
            matrix[label_idx[t]][label_idx[p]] += 1

        return VisualizationData(
            chart_kind=ChartKind.CONFUSION_MATRIX,
            title="State Prediction Confusion Matrix",
            x_label="Predicted State",
            y_label="True State",
            series_labels=labels,
            metadata={"matrix": matrix, "labels": labels},
        )

    def transition_matrix(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """State transition frequency matrix."""
        transitions: Counter[Tuple[str, str]] = Counter()
        for t in traces:
            for i in range(1, len(t.state_history)):
                src = t.state_history[i - 1].predicted_state
                dst = t.state_history[i].predicted_state
                transitions[(src, dst)] += 1
        if not transitions:
            return None

        states = sorted(set(s for pair in transitions for s in pair))
        total = sum(transitions.values())
        matrix = [
            [_safe_div(transitions.get((s, d), 0), total) for d in states]
            for s in states
        ]

        return VisualizationData(
            chart_kind=ChartKind.TRANSITION_MATRIX,
            title="State Transition Frequency Matrix",
            x_label="To State",
            y_label="From State",
            series_labels=states,
            metadata={"matrix": matrix, "states": states},
        )

    def latency_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Per-checkpoint latency curve (averaged)."""
        all_latencies: Dict[int, List[float]] = defaultdict(list)
        for t in traces:
            for snap in t.telemetry_history:
                all_latencies[snap.checkpoint_index].append(snap.latency_ms)
        if not all_latencies:
            return None

        sorted_idx = sorted(all_latencies.keys())
        return VisualizationData(
            chart_kind=ChartKind.LATENCY_CURVE,
            title="Average Latency Over Checkpoints",
            x_label="Checkpoint Index",
            y_label="Latency (ms)",
            x_values=sorted_idx,
            y_values=[_safe_div(sum(all_latencies[i]), len(all_latencies[i])) for i in sorted_idx],
        )

    def recovery_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Cumulative recovery events over execution index."""
        if not traces:
            return None
        x_values: List[int] = []
        y_values: List[int] = []
        cumulative = 0
        for i, t in enumerate(traces, 1):
            cumulative += len(t.recovery_events)
            x_values.append(i)
            y_values.append(cumulative)
        if cumulative == 0:
            return None
        return VisualizationData(
            chart_kind=ChartKind.RECOVERY_CURVE,
            title="Cumulative Recovery Events",
            x_label="Execution Index",
            y_label="Cumulative Recoveries",
            x_values=x_values,
            y_values=y_values,
        )

    def token_usage_curve(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Per-checkpoint token count curve (averaged)."""
        all_tokens: Dict[int, List[int]] = defaultdict(list)
        for t in traces:
            for snap in t.telemetry_history:
                all_tokens[snap.checkpoint_index].append(snap.token_count)
        if not all_tokens:
            return None

        sorted_idx = sorted(all_tokens.keys())
        return VisualizationData(
            chart_kind=ChartKind.TOKEN_USAGE_CURVE,
            title="Average Token Usage Over Checkpoints",
            x_label="Checkpoint Index",
            y_label="Token Count",
            x_values=sorted_idx,
            y_values=[_safe_div(sum(all_tokens[i]), len(all_tokens[i])) for i in sorted_idx],
        )

    def intervention_timeline(self, traces: Sequence[ExecutionTrace]) -> VisualizationData | None:
        """Timeline of controller interventions."""
        events: List[Dict[str, Any]] = []
        for t in traces:
            for snap in t.controller_decisions:
                events.append({
                    "trace_id": t.trace_id,
                    "checkpoint_index": snap.checkpoint_index,
                    "action": snap.action,
                    "success": snap.success,
                    "timestamp": snap.timestamp,
                })
        if not events:
            return None
        return VisualizationData(
            chart_kind=ChartKind.INTERVENTION_TIMELINE,
            title="Controller Intervention Timeline",
            x_label="Checkpoint Index",
            y_label="Intervention Action",
            metadata={"events": events},
        )
