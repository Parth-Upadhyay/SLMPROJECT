"""
Result Export Module
=====================

Export evaluation results to CSV, JSON, Markdown, and LaTeX.
Generates publication-ready tables with significance markers and
bold best-in-class values.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.exceptions import ExportError
from V3_COLAB.evaluation.types import (
    ExperimentResult,
    ExportFormat,
    MetricResult,
    SignificanceLevel,
)
from V3_COLAB.evaluation.ablation import AblationResult, ContributionRow

logger = logging.getLogger("EvalExport")


# ============================================================================
# HELPERS
# ============================================================================

def _fmt_value(v: float, decimals: int = 4) -> str:
    """Format a float to a fixed number of decimal places."""
    if abs(v) >= 1000:
        return f"{v:,.{decimals}f}"
    return f"{v:.{decimals}f}"


def _significance_marker(sig: SignificanceLevel) -> str:
    """Return the publication-standard significance marker."""
    return sig.value if sig != SignificanceLevel.NOT_SIGNIFICANT else ""


def _bold_if_best(value: str, is_best: bool, fmt: ExportFormat) -> str:
    """Bold the value if it is best-in-class."""
    if not is_best:
        return value
    if fmt == ExportFormat.LATEX:
        return f"\\textbf{{{value}}}"
    if fmt in (ExportFormat.MARKDOWN,):
        return f"**{value}**"
    return value


# ============================================================================
# METRIC TABLE EXPORT
# ============================================================================

class ResultExporter:
    """Exports evaluation results to multiple formats."""

    def export_metrics(
        self,
        metrics: Sequence[MetricResult],
        fmt: ExportFormat,
        title: str = "Evaluation Results",
    ) -> str:
        """Export a flat list of metrics to the specified format."""
        if fmt == ExportFormat.CSV:
            return self._metrics_to_csv(metrics)
        if fmt == ExportFormat.JSON:
            return self._metrics_to_json(metrics)
        if fmt == ExportFormat.MARKDOWN:
            return self._metrics_to_markdown(metrics, title)
        if fmt == ExportFormat.LATEX:
            return self._metrics_to_latex(metrics, title)
        raise ExportError(f"Unsupported format: {fmt}")

    def export_contribution_table(
        self,
        rows: Sequence[ContributionRow],
        fmt: ExportFormat,
        title: str = "Module Contribution Analysis",
    ) -> str:
        """Export an ablation contribution table."""
        if fmt == ExportFormat.CSV:
            return self._contributions_to_csv(rows)
        if fmt == ExportFormat.JSON:
            return self._contributions_to_json(rows)
        if fmt == ExportFormat.MARKDOWN:
            return self._contributions_to_markdown(rows, title)
        if fmt == ExportFormat.LATEX:
            return self._contributions_to_latex(rows, title)
        raise ExportError(f"Unsupported format: {fmt}")

    def export_experiment(
        self,
        result: ExperimentResult,
        fmt: ExportFormat,
        output_path: str | Path | None = None,
    ) -> str:
        """Export a full experiment result."""
        content = self.export_metrics(result.metrics, fmt)
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            logger.info("Exported results to %s.", path)
        return content

    # ── CSV ───────────────────────────────────────────────────────

    def _metrics_to_csv(self, metrics: Sequence[MetricResult]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["metric", "value", "timestamp"])
        for m in metrics:
            writer.writerow([m.name, _fmt_value(m.value), m.timestamp])
        return buf.getvalue()

    def _contributions_to_csv(self, rows: Sequence[ContributionRow]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "component", "baseline", "abs_acc_Δ", "rel_acc_Δ",
            "latency_Δ_ms", "token_Δ", "memory_Δ_bytes",
            "health_Δ", "failure_pred_Δ", "intervention_Δ",
            "p_ttest", "p_wilcoxon", "cohens_d", "cliffs_delta", "significance",
        ])
        for r in rows:
            writer.writerow([
                r.component, r.baseline_label,
                _fmt_value(r.absolute_accuracy_change),
                _fmt_value(r.relative_accuracy_change),
                _fmt_value(r.latency_diff_ms, 2),
                _fmt_value(r.token_diff, 0),
                _fmt_value(r.memory_diff_bytes, 0),
                _fmt_value(r.health_score_diff),
                _fmt_value(r.failure_prediction_diff),
                _fmt_value(r.intervention_diff, 0),
                _fmt_value(r.p_value_ttest),
                _fmt_value(r.p_value_wilcoxon),
                _fmt_value(r.cohens_d),
                _fmt_value(r.cliffs_delta),
                r.significance.value,
            ])
        return buf.getvalue()

    # ── JSON ──────────────────────────────────────────────────────

    def _metrics_to_json(self, metrics: Sequence[MetricResult]) -> str:
        data = [
            {"name": m.name, "value": m.value, "timestamp": m.timestamp, "metadata": m.metadata}
            for m in metrics
        ]
        return json.dumps(data, indent=2)

    def _contributions_to_json(self, rows: Sequence[ContributionRow]) -> str:
        data = []
        for r in rows:
            data.append({
                "component": r.component,
                "baseline": r.baseline_label,
                "variant": r.variant_label,
                "absolute_accuracy_change": r.absolute_accuracy_change,
                "relative_accuracy_change": r.relative_accuracy_change,
                "latency_diff_ms": r.latency_diff_ms,
                "token_diff": r.token_diff,
                "memory_diff_bytes": r.memory_diff_bytes,
                "health_score_diff": r.health_score_diff,
                "failure_prediction_diff": r.failure_prediction_diff,
                "intervention_diff": r.intervention_diff,
                "p_value_ttest": r.p_value_ttest,
                "p_value_wilcoxon": r.p_value_wilcoxon,
                "cohens_d": r.cohens_d,
                "cliffs_delta": r.cliffs_delta,
                "significance": r.significance.value,
            })
        return json.dumps(data, indent=2)

    # ── Markdown ──────────────────────────────────────────────────

    def _metrics_to_markdown(
        self,
        metrics: Sequence[MetricResult],
        title: str,
    ) -> str:
        lines = [f"# {title}", "", "| Metric | Value |", "|:---|---:|"]
        for m in metrics:
            lines.append(f"| {m.name} | {_fmt_value(m.value)} |")
        return "\n".join(lines)

    def _contributions_to_markdown(
        self,
        rows: Sequence[ContributionRow],
        title: str,
    ) -> str:
        lines = [
            f"# {title}",
            "",
            "| Component | Δ Accuracy | Δ Latency (ms) | Δ Tokens | Cohen's d | Sig. |",
            "|:---|---:|---:|---:|---:|:---:|",
        ]
        # Identify best accuracy improvement
        best_acc = max((r.absolute_accuracy_change for r in rows), default=0.0) if rows else 0.0
        for r in rows:
            acc_str = _fmt_value(r.absolute_accuracy_change)
            is_best = r.absolute_accuracy_change == best_acc and best_acc > 0
            acc_str = _bold_if_best(acc_str, is_best, ExportFormat.MARKDOWN)
            sig = _significance_marker(r.significance)
            lines.append(
                f"| {r.component} | {acc_str}{sig} | {_fmt_value(r.latency_diff_ms, 2)} "
                f"| {_fmt_value(r.token_diff, 0)} | {_fmt_value(r.cohens_d)} | {r.significance.value} |"
            )
        return "\n".join(lines)

    # ── LaTeX ─────────────────────────────────────────────────────

    def _metrics_to_latex(
        self,
        metrics: Sequence[MetricResult],
        title: str,
    ) -> str:
        lines = [
            f"% {title}",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{title}}}",
            "\\begin{tabular}{lr}",
            "\\toprule",
            "\\textbf{Metric} & \\textbf{Value} \\\\",
            "\\midrule",
        ]
        for m in metrics:
            name_escaped = m.name.replace("_", "\\_")
            lines.append(f"{name_escaped} & {_fmt_value(m.value)} \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        return "\n".join(lines)

    def _contributions_to_latex(
        self,
        rows: Sequence[ContributionRow],
        title: str,
    ) -> str:
        lines = [
            f"% {title}",
            "\\begin{table*}[htbp]",
            "\\centering",
            f"\\caption{{{title}}}",
            "\\begin{tabular}{lrrrrc}",
            "\\toprule",
            "\\textbf{Component} & \\textbf{$\\Delta$ Acc.} & \\textbf{$\\Delta$ Lat. (ms)} "
            "& \\textbf{$\\Delta$ Tokens} & \\textbf{Cohen's $d$} & \\textbf{Sig.} \\\\",
            "\\midrule",
        ]
        best_acc = max((r.absolute_accuracy_change for r in rows), default=0.0) if rows else 0.0
        for r in rows:
            comp = r.component.replace("_", "\\_")
            acc_str = _fmt_value(r.absolute_accuracy_change)
            is_best = r.absolute_accuracy_change == best_acc and best_acc > 0
            acc_str = _bold_if_best(acc_str, is_best, ExportFormat.LATEX)
            sig = _significance_marker(r.significance)
            lines.append(
                f"{comp} & {acc_str}$^{{{sig}}}$ & {_fmt_value(r.latency_diff_ms, 2)} "
                f"& {_fmt_value(r.token_diff, 0)} & {_fmt_value(r.cohens_d)} & {r.significance.value} \\\\"
            )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        return "\n".join(lines)
