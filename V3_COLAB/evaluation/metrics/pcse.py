"""
PCSE (Probabilistic Cognitive State Estimator) Evaluation Metrics
==================================================================

Evaluates hidden-state estimation quality: state accuracy, macro/micro/weighted
F1, precision, recall, transition accuracy, confusion matrix, prediction
confidence, NLL, Brier score, ECE, state duration, occupancy, and transition
frequency.

The module is **estimator-agnostic**: it evaluates ``StateSnapshot`` records
without knowing whether they were produced by a rule-based classifier, a DTMC,
or any future estimator.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Set, Tuple

from V3_COLAB.evaluation.exceptions import MetricError
from V3_COLAB.evaluation.types import ExecutionTrace, MetricResult

logger = logging.getLogger("EvalMetrics.PCSE")


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class PCSEMetrics:
    """Hidden-state estimation evaluation suite.

    Evaluates predicted states against ground-truth states stored in
    ``StateSnapshot.predicted_state`` and ``StateSnapshot.ground_truth_state``.
    """

    @property
    def name(self) -> str:
        return "pcse"

    def compute(self, traces: Sequence[ExecutionTrace]) -> List[MetricResult]:
        if not traces:
            return []

        now = time.time()
        results: List[MetricResult] = []

        y_true: List[str] = []
        y_pred: List[str] = []
        confidences: List[float] = []
        prob_dists: List[Dict[str, float]] = []

        transition_correct = 0
        transition_total = 0

        state_durations: Dict[str, List[int]] = defaultdict(list)
        state_occupancy: Counter[str] = Counter()

        transition_counts: Counter[Tuple[str, str]] = Counter()

        for trace in traces:
            prev_true: str | None = None
            prev_pred: str | None = None
            current_duration = 0
            current_state: str | None = None

            for snap in trace.state_history:
                if not snap.ground_truth_state:
                    continue

                y_true.append(snap.ground_truth_state)
                y_pred.append(snap.predicted_state)
                confidences.append(snap.confidence)
                prob_dists.append(snap.state_probabilities)

                state_occupancy[snap.ground_truth_state] += 1

                # Duration tracking
                if snap.ground_truth_state == current_state:
                    current_duration += 1
                else:
                    if current_state is not None:
                        state_durations[current_state].append(current_duration)
                    current_state = snap.ground_truth_state
                    current_duration = 1

                # Transition accuracy
                if prev_true is not None:
                    true_transition = (prev_true, snap.ground_truth_state)
                    pred_transition = (prev_pred, snap.predicted_state)
                    transition_counts[true_transition] += 1
                    transition_total += 1
                    if true_transition == pred_transition:
                        transition_correct += 1

                prev_true = snap.ground_truth_state
                prev_pred = snap.predicted_state

            # Final duration segment
            if current_state is not None:
                state_durations[current_state].append(current_duration)

        if not y_true:
            logger.info("No PCSE snapshots with ground truth found; PCSE metrics skipped.")
            return results

        n = len(y_true)
        labels: List[str] = sorted(set(y_true) | set(y_pred))

        # ── State Accuracy ────────────────────────────────────────
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        results.append(MetricResult("state_accuracy", _safe_div(correct, n), timestamp=now))

        # ── Per-class P / R / F1 + Macro / Micro / Weighted ──────
        tp: Counter[str] = Counter()
        fp: Counter[str] = Counter()
        fn: Counter[str] = Counter()
        support: Counter[str] = Counter()

        for t, p in zip(y_true, y_pred):
            support[t] += 1
            if t == p:
                tp[t] += 1
            else:
                fp[p] += 1
                fn[t] += 1

        per_class_precision: Dict[str, float] = {}
        per_class_recall: Dict[str, float] = {}
        per_class_f1: Dict[str, float] = {}

        for label in labels:
            prec = _safe_div(tp[label], tp[label] + fp[label])
            rec = _safe_div(tp[label], tp[label] + fn[label])
            f1 = _safe_div(2 * prec * rec, prec + rec)
            per_class_precision[label] = prec
            per_class_recall[label] = rec
            per_class_f1[label] = f1

        # Macro F1
        macro_f1 = _safe_div(sum(per_class_f1.values()), len(labels))
        results.append(MetricResult("macro_f1", macro_f1, timestamp=now))

        # Micro F1
        total_tp = sum(tp.values())
        total_fp = sum(fp.values())
        total_fn = sum(fn.values())
        micro_prec = _safe_div(total_tp, total_tp + total_fp)
        micro_rec = _safe_div(total_tp, total_tp + total_fn)
        micro_f1 = _safe_div(2 * micro_prec * micro_rec, micro_prec + micro_rec)
        results.append(MetricResult("micro_f1", micro_f1, timestamp=now))

        # Weighted F1
        weighted_f1 = _safe_div(
            sum(per_class_f1.get(label, 0.0) * support[label] for label in labels),
            n,
        )
        results.append(MetricResult("weighted_f1", weighted_f1, timestamp=now))

        # Overall precision / recall
        results.append(MetricResult("precision", micro_prec, timestamp=now))
        results.append(MetricResult("recall", micro_rec, timestamp=now))

        # ── Transition Accuracy ───────────────────────────────────
        results.append(MetricResult(
            "transition_accuracy",
            _safe_div(transition_correct, transition_total),
            timestamp=now,
        ))

        # ── Confusion Matrix ─────────────────────────────────────
        confusion: Dict[str, Dict[str, int]] = {l: {l2: 0 for l2 in labels} for l in labels}
        for t, p in zip(y_true, y_pred):
            confusion[t][p] += 1
        results.append(MetricResult(
            "confusion_matrix",
            0.0,  # Value is in metadata
            metadata={"matrix": confusion, "labels": labels},
            timestamp=now,
        ))

        # ── Average Prediction Confidence ─────────────────────────
        avg_conf = _safe_div(sum(confidences), len(confidences))
        results.append(MetricResult("avg_prediction_confidence", avg_conf, timestamp=now))

        # ── Negative Log-Likelihood ───────────────────────────────
        nll_total = 0.0
        nll_count = 0
        for i, (true_label, dist) in enumerate(zip(y_true, prob_dists)):
            prob = dist.get(true_label, 1e-10)
            prob = max(prob, 1e-10)  # Prevent log(0)
            nll_total += -math.log(prob)
            nll_count += 1
        results.append(MetricResult(
            "negative_log_likelihood",
            _safe_div(nll_total, nll_count),
            timestamp=now,
        ))

        # ── Brier Score ───────────────────────────────────────────
        brier_total = 0.0
        for i, (true_label, dist) in enumerate(zip(y_true, prob_dists)):
            for label in labels:
                target = 1.0 if label == true_label else 0.0
                prob = dist.get(label, 0.0)
                brier_total += (prob - target) ** 2
        brier_score = _safe_div(brier_total, n * len(labels))
        results.append(MetricResult("brier_score", brier_score, timestamp=now))

        # ── Expected Calibration Error ────────────────────────────
        num_bins = 10
        bin_confidences: List[List[float]] = [[] for _ in range(num_bins)]
        bin_accuracies: List[List[float]] = [[] for _ in range(num_bins)]

        for i in range(n):
            conf = confidences[i]
            acc = 1.0 if y_true[i] == y_pred[i] else 0.0
            bin_idx = min(int(conf * num_bins), num_bins - 1)
            bin_confidences[bin_idx].append(conf)
            bin_accuracies[bin_idx].append(acc)

        ece = 0.0
        for b in range(num_bins):
            if bin_confidences[b]:
                avg_c = _safe_div(sum(bin_confidences[b]), len(bin_confidences[b]))
                avg_a = _safe_div(sum(bin_accuracies[b]), len(bin_accuracies[b]))
                ece += (len(bin_confidences[b]) / n) * abs(avg_a - avg_c)
        results.append(MetricResult("expected_calibration_error", ece, timestamp=now))

        # ── Average State Duration ────────────────────────────────
        all_durations = [d for durs in state_durations.values() for d in durs]
        results.append(MetricResult(
            "avg_state_duration",
            _safe_div(sum(all_durations), len(all_durations)) if all_durations else 0.0,
            timestamp=now,
        ))

        # ── State Occupancy ───────────────────────────────────────
        total_occ = sum(state_occupancy.values())
        occupancy_fractions = {s: _safe_div(c, total_occ) for s, c in state_occupancy.items()}
        results.append(MetricResult(
            "state_occupancy",
            0.0,
            metadata={"occupancy": occupancy_fractions},
            timestamp=now,
        ))

        # ── Transition Frequency ──────────────────────────────────
        total_trans = sum(transition_counts.values())
        transition_freqs = {
            f"{src}->{dst}": _safe_div(count, total_trans)
            for (src, dst), count in transition_counts.items()
        }
        results.append(MetricResult(
            "transition_frequency",
            0.0,
            metadata={"frequencies": transition_freqs},
            timestamp=now,
        ))

        logger.info(
            "PCSEMetrics: state_acc=%.4f, macro_f1=%.4f, brier=%.4f, ece=%.4f",
            _safe_div(correct, n), macro_f1, brier_score, ece,
        )
        return results
