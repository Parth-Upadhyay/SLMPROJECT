"""
Failure Prediction Evaluation Metrics
=======================================

Evaluates failure prediction quality: precision, recall, F1, ROC-AUC,
PR-AUC, false positive/negative rates, detection lead time, mean warning
time, false alarm rate, and missed failure rate.

Input: ``FailurePredictionSnapshot`` records on each ``ExecutionTrace``.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.Failure")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _compute_auc(points: List[Tuple[float, float]]) -> float:
    """Trapezoidal AUC from a list of (x, y) points sorted by x."""
    if len(points) < 2:
        return 0.0
    points = sorted(points, key=lambda p: p[0])
    auc = 0.0
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = (points[i][1] + points[i - 1][1]) / 2.0
        auc += dx * dy
    return auc


class FailurePredictionMetrics:
    """Failure prediction quality evaluation suite."""

    @property
    def name(self) -> str:
        return "failure_prediction"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        y_true: List[int] = []
        y_pred: List[int] = []
        y_scores: List[float] = []
        lead_times: List[int] = []
        warning_times: List[float] = []

        for trace in traces:
            for snap in trace.failure_predictions:
                actual = 1 if snap.actual_failure else 0
                predicted = 1 if snap.predicted_failure else 0
                y_true.append(actual)
                y_pred.append(predicted)
                y_scores.append(snap.prediction_confidence)

                if snap.predicted_failure and snap.actual_failure:
                    lead_times.append(snap.lead_time_steps)
                if snap.predicted_failure:
                    warning_times.append(snap.timestamp)

        if not y_true:
            logger.info("No failure prediction snapshots found; failure metrics skipped.")
            return results

        n = len(y_true)

        # ── Confusion counts ──────────────────────────────────────
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
        tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        results.append(MetricResult("prediction_precision", precision, timestamp=now))
        results.append(MetricResult("prediction_recall", recall, timestamp=now))
        results.append(MetricResult("prediction_f1", f1, timestamp=now))

        # ── False rates ───────────────────────────────────────────
        fpr = _safe_div(fp, fp + tn)
        fnr = _safe_div(fn, fn + tp)
        results.append(MetricResult("false_positive_rate", fpr, timestamp=now))
        results.append(MetricResult("false_negative_rate", fnr, timestamp=now))

        # ── ROC-AUC ──────────────────────────────────────────────
        roc_points = self._compute_roc_points(y_true, y_scores)
        roc_auc = _compute_auc(roc_points)
        results.append(MetricResult(
            "roc_auc",
            roc_auc,
            metadata={"roc_points": [(round(x, 4), round(y, 4)) for x, y in roc_points]},
            timestamp=now,
        ))

        # ── PR-AUC ───────────────────────────────────────────────
        pr_points = self._compute_pr_points(y_true, y_scores)
        pr_auc = _compute_auc(pr_points)
        results.append(MetricResult(
            "pr_auc",
            pr_auc,
            metadata={"pr_points": [(round(x, 4), round(y, 4)) for x, y in pr_points]},
            timestamp=now,
        ))

        # ── Detection Lead Time ───────────────────────────────────
        avg_lead = _safe_div(sum(lead_times), len(lead_times)) if lead_times else 0.0
        results.append(MetricResult("detection_lead_time", avg_lead, timestamp=now))

        # ── Mean Warning Time ─────────────────────────────────────
        avg_warn = _safe_div(sum(warning_times), len(warning_times)) if warning_times else 0.0
        results.append(MetricResult("mean_warning_time", avg_warn, timestamp=now))

        # ── False Alarm Rate & Missed Failure Rate ────────────────
        total_alarms = tp + fp
        false_alarm_rate = _safe_div(fp, total_alarms)
        total_failures = tp + fn
        missed_rate = _safe_div(fn, total_failures)
        results.append(MetricResult("false_alarm_rate", false_alarm_rate, timestamp=now))
        results.append(MetricResult("missed_failure_rate", missed_rate, timestamp=now))

        logger.info("FailurePredictionMetrics: prec=%.4f, rec=%.4f, f1=%.4f, roc_auc=%.4f", precision, recall, f1, roc_auc)
        return results

    @staticmethod
    def _compute_roc_points(
        y_true: List[int],
        y_scores: List[float],
    ) -> List[Tuple[float, float]]:
        """Compute ROC curve points (FPR, TPR) at various thresholds."""
        thresholds = sorted(set(y_scores), reverse=True)
        points: List[Tuple[float, float]] = [(0.0, 0.0)]
        total_pos = sum(y_true)
        total_neg = len(y_true) - total_pos

        if total_pos == 0 or total_neg == 0:
            return [(0.0, 0.0), (1.0, 1.0)]

        for thresh in thresholds:
            tp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 1)
            fp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 0)
            tpr = _safe_div(tp, total_pos)
            fpr_val = _safe_div(fp, total_neg)
            points.append((fpr_val, tpr))

        points.append((1.0, 1.0))
        return sorted(set(points), key=lambda p: (p[0], p[1]))

    @staticmethod
    def _compute_pr_points(
        y_true: List[int],
        y_scores: List[float],
    ) -> List[Tuple[float, float]]:
        """Compute precision-recall curve points."""
        thresholds = sorted(set(y_scores), reverse=True)
        points: List[Tuple[float, float]] = []
        total_pos = sum(y_true)

        if total_pos == 0:
            return [(0.0, 1.0), (1.0, 0.0)]

        for thresh in thresholds:
            tp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 1)
            fp = sum(1 for t, s in zip(y_true, y_scores) if s >= thresh and t == 0)
            prec = _safe_div(tp, tp + fp)
            rec = _safe_div(tp, total_pos)
            points.append((rec, prec))

        points.append((1.0, 0.0))
        return sorted(set(points), key=lambda p: p[0])
