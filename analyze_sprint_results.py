"""
Analyze multi-model × multi-dataset sprint results.
Generates publication-ready figures (300 DPI) and summary tables
for each dataset (MATH-500, GSM8K, GPQA) and combined.

Results layout expected:
  results_sprint/
    math500/  *_final.json
    gsm8k/    *_final.json
    gpqa/     *_final.json
    all_results_master.json
"""
import sys, io
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import pandas as pd

RESULTS_DIR = Path("results_sprint")

MODELS_LIST = ["phi4_mini", "phi3_small", "llama3_2", "mistral7b"]
MODEL_DISPLAY = {
    "phi4_mini":  "Phi-4-mini (3.8B)",
    "phi3_small": "Phi-3.5-mini (3.8B)",
    "llama3_2":   "Llama-3.2 (3B)",
    "mistral7b":  "Mistral-7B",
}
MODEL_COLORS = {
    "phi4_mini":  "#1f77b4",
    "phi3_small": "#2ca02c",
    "llama3_2":   "#ff7f0e",
    "mistral7b":  "#d62728",
}
DATASETS = ["math500", "gsm8k", "gpqa"]
DATASET_DISPLAY = {
    "math500": "MATH-500",
    "gsm8k":   "GSM8K",
    "gpqa":    "GPQA Diamond",
}
K_VALUES = [1, 3, 5]
K_LABELS = {
    1: "Baseline (k=1)",
    3: "SC (k=3)",
    5: "SC (k=5)",
}


# ============================================================
# DATA LOADING
# ============================================================
def load_all_results():
    """Load from master JSON, then supplement from per-dataset subfolder files."""
    results = {}

    master_file = RESULTS_DIR / "all_results_master.json"
    if master_file.exists():
        with open(master_file, "r", encoding="utf-8") as f:
            results = json.load(f)

    # Walk per-dataset subfolders for any missing data
    for dataset in DATASETS:
        ddir = RESULTS_DIR / dataset
        if not ddir.exists():
            continue
        for fp in ddir.glob("*_final.json"):
            # Build lookup keys
            data = json.load(open(fp, "r", encoding="utf-8"))
            # dataset__modelkey_kN
            cfg = data.get("config", {})
            solver = cfg.get("solver", "unknown")
            k = cfg.get("k_max", 0)
            model_id = (solver.replace(":", "_").replace(".", "_")
                        .replace("-", "_").replace("/", "_"))
            full_key = f"{dataset}__{model_id}_k{k}"
            if full_key not in results:
                results[full_key] = data
            # Legacy MATH-500 flat key
            if dataset == "math500":
                for mk in MODELS_LIST:
                    if mk.replace("_", "") in model_id.replace("_", "").lower() or \
                       model_id.replace("_", "").lower() in mk.replace("_", ""):
                        legacy = f"{mk}_k{k}"
                        if legacy not in results:
                            results[legacy] = data

    # Also scan top-level *_final.json (old format)
    for fp in RESULTS_DIR.glob("*_final.json"):
        key = fp.stem.replace("_final", "")
        if key not in results:
            try:
                results[key] = json.load(open(fp, "r", encoding="utf-8"))
            except Exception:
                pass

    return results


def find_result(results, dataset, model_key, k_val):
    """Try dataset-scoped key formats to find a result."""
    attempts = [
        # New format: dataset__modelkey_kN
        f"{dataset}__{model_key}_k{k_val}",
    ]
    # Also try with solver name variations
    solver_variants = {
        "phi4_mini":  ["phi4_mini_latest", "phi4mini_latest"],
        "phi3_small": ["phi3_5_latest", "phi3small_latest", "phi3_5latest"],
        "llama3_2":   ["llama3_2", "llama32", "llama_3_2"],
        "mistral7b":  ["mistral_7b", "mistral7b_latest"],
    }
    for variant in solver_variants.get(model_key, []):
        attempts.append(f"{dataset}__{variant}_k{k_val}")

    # Legacy fallback: ONLY for math500
    if dataset == "math500":
        attempts.append(f"{model_key}_k{k_val}")
        for variant in solver_variants.get(model_key, []):
            attempts.append(f"{variant}_k{k_val}")

    for key in attempts:
        if key in results:
            return results[key]
    return None


def extract_calibration_data(results, dataset, model_key, k_val):
    """Extract agreement_rate → correctness pairs."""
    data = find_result(results, dataset, model_key, k_val)
    if data is None or "results" not in data:
        return np.array([]), np.array([])

    agreements, corrects = [], []
    for r in data["results"]:
        if "agreement_rate" in r and r.get("correct") is not None:
            agreements.append(float(r["agreement_rate"]))
            corrects.append(1 if r["correct"] else 0)
    return np.array(agreements), np.array(corrects)


def compute_calibration_curve(agreements, corrects, num_bins=8):
    if len(agreements) == 0:
        return np.array([]), np.array([])
    bins = np.linspace(0, 1.01, num_bins + 1)
    centers, accs = [], []
    for i in range(len(bins) - 1):
        mask = (agreements >= bins[i]) & (agreements < bins[i+1])
        if mask.sum() > 0:
            centers.append((bins[i] + bins[i+1]) / 2)
            accs.append(corrects[mask].mean())
    return np.array(centers), np.array(accs)


# ============================================================
# FIGURE 1: Calibration Curves (per dataset)
# ============================================================
def create_calibration_figures(results):
    for dataset in DATASETS:
        # 4 models + 1 cross-model overlay = 5 panels (use 2x3 grid)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        for idx, model_key in enumerate(MODELS_LIST):
            ax = axes[idx]
            for k_val, ls in [(5, '-'), (3, '--')]:
                ags, cors = extract_calibration_data(results, dataset, model_key, k_val)
                if len(ags) == 0:
                    continue
                bc, ba = compute_calibration_curve(ags, cors, num_bins=8)
                ax.plot(bc, ba, marker='o', linewidth=2, linestyle=ls,
                        color=MODEL_COLORS.get(model_key, 'blue'),
                        label=f"k={k_val}", alpha=0.85)
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1, label='Perfect')
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel('Agreement Rate', fontsize=11, fontweight='bold')
            ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
            ax.set_title(MODEL_DISPLAY.get(model_key, model_key), fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            h, l = ax.get_legend_handles_labels()
            if h:
                ax.legend(fontsize=9)

        # 5th panel: cross-model overlay at k=5
        ax_overlay = axes[len(MODELS_LIST)]
        for model_key in MODELS_LIST:
            ags, cors = extract_calibration_data(results, dataset, model_key, 5)
            if len(ags) == 0:
                continue
            bc, ba = compute_calibration_curve(ags, cors, num_bins=8)
            ax_overlay.plot(bc, ba, marker='s', linewidth=2,
                            color=MODEL_COLORS.get(model_key, 'blue'),
                            label=MODEL_DISPLAY.get(model_key, model_key), alpha=0.85)
        ax_overlay.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1, label='Perfect')
        ax_overlay.set_xlim(-0.05, 1.05); ax_overlay.set_ylim(-0.05, 1.05)
        ax_overlay.set_xlabel('Agreement Rate', fontsize=11, fontweight='bold')
        ax_overlay.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax_overlay.set_title('Cross-Model Overlay (k=5)', fontsize=12, fontweight='bold')
        ax_overlay.grid(True, alpha=0.3)
        h, l = ax_overlay.get_legend_handles_labels()
        if h:
            ax_overlay.legend(fontsize=8)

        # Hide any unused remaining axes
        for rem in range(len(MODELS_LIST) + 1, len(axes)):
            fig.delaxes(axes[rem])

        fig.suptitle(f'Calibration Curves: {DATASET_DISPLAY.get(dataset, dataset)}',
                     fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        out = RESULTS_DIR / f"fig1_calibration_{dataset}.png"
        plt.savefig(out, dpi=300, bbox_inches='tight')
        print(f"  Saved: {out}")
        plt.close()


# ============================================================
# FIGURE 2: Pareto Frontier (per dataset + combined)
# ============================================================
def create_pareto_figures(results):
    for dataset in DATASETS:
        fig, ax = plt.subplots(figsize=(11, 7))
        markers = {1: '^', 3: 'o', 5: 's'}

        for model_key in MODELS_LIST:
            lats, accs = {}, {}
            for k_val in K_VALUES:
                data = find_result(results, dataset, model_key, k_val)
                if data and "metrics" in data:
                    m = data["metrics"]
                    lats[k_val] = m.get("avg_latency_seconds", m.get("median_latency_seconds", 0))
                    accs[k_val] = m.get("accuracy_percent", 0)

            for k_val in K_VALUES:
                if k_val in lats:
                    label = f"{MODEL_DISPLAY.get(model_key, model_key)} [{K_LABELS.get(k_val, f'k={k_val}')}]"
                    ax.scatter(lats[k_val], accs[k_val], s=220 if k_val != 1 else 260,
                               marker=markers[k_val], color=MODEL_COLORS.get(model_key, '#333'),
                               edgecolors='black', linewidth=1.5, alpha=0.85,
                               label=label, zorder=4)
            # Arrow: Baseline (k=1) -> SC (k=3)
            if 1 in lats and 3 in lats:
                ax.annotate('', xy=(lats[3], accs[3]), xytext=(lats[1], accs[1]),
                            arrowprops=dict(arrowstyle='->', color=MODEL_COLORS.get(model_key, '#333'),
                                           lw=2.0, linestyle=':', alpha=0.6))
            # Arrow: SC (k=3) -> SC (k=5)
            if 3 in lats and 5 in lats:
                ax.annotate('', xy=(lats[5], accs[5]), xytext=(lats[3], accs[3]),
                            arrowprops=dict(arrowstyle='->', color=MODEL_COLORS.get(model_key, '#333'),
                                           lw=2.5, alpha=0.6))

        ax.set_xlabel('Avg Latency per Question (s)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Pareto Frontier: {DATASET_DISPLAY.get(dataset, dataset)}\n(Triangles=Baseline k=1, Circles=SC k=3, Squares=SC k=5)',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc='lower right', fontsize=9, framealpha=0.95)
        plt.tight_layout()
        out = RESULTS_DIR / f"fig2_pareto_{dataset}.png"
        plt.savefig(out, dpi=300, bbox_inches='tight')
        print(f"  Saved: {out}")
        plt.close()

    # Also: combined Pareto across datasets (k=5 only)
    fig, ax = plt.subplots(figsize=(13, 8))
    ds_markers = {"math500": 'o', "gsm8k": 's', "gpqa": '^'}
    ds_colors_main = {"math500": "#1f77b4", "gsm8k": "#ff7f0e", "gpqa": "#9467bd"}

    for dataset in DATASETS:
        for model_key in MODELS_LIST:
            data = find_result(results, dataset, model_key, 5)
            if data and "metrics" in data:
                m = data["metrics"]
                lat = m.get("avg_latency_seconds", 0)
                acc = m.get("accuracy_percent", 0)
                if lat and acc:
                    ax.scatter(lat, acc, s=180,
                               marker=ds_markers.get(dataset, 'o'),
                               color=ds_colors_main.get(dataset, '#333'),
                               edgecolors='black', linewidth=1.2, alpha=0.8,
                               label=f"{DATASET_DISPLAY.get(dataset, dataset)} | {MODEL_DISPLAY.get(model_key, model_key)}")

    ax.set_xlabel('Avg Latency per Question (s)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Combined Pareto: All Datasets × All Models (k=5)\n(Circle=MATH-500, Square=GSM8K, Triangle=GPQA)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:12], labels[:12], loc='lower right', fontsize=8, framealpha=0.9)
    plt.tight_layout()
    out = RESULTS_DIR / "fig2_pareto_combined.png"
    plt.savefig(out, dpi=300, bbox_inches='tight')
    print(f"  Saved: {out}")
    plt.close()


# ============================================================
# FIGURE 3: Agreement Distribution (per dataset)
# ============================================================
def create_distribution_figures(results):
    for dataset in DATASETS:
        # Show distributions for SC k=3 and k=5
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for k_idx, k_val in enumerate([3, 5]):
            ax = axes[k_idx]
            all_ags = []
            for model_key in MODELS_LIST:
                ags, _ = extract_calibration_data(results, dataset, model_key, k_val)
                all_ags.extend(ags.tolist())
            if all_ags:
                ax.hist(all_ags, bins=25, alpha=0.75, color='steelblue', edgecolor='black')
                mu = np.mean(all_ags)
                ax.axvline(mu, color='red', linestyle='--', linewidth=2, label=f'Mean: {mu:.3f}')
                ax.set_xlabel('Agreement Rate', fontsize=11, fontweight='bold')
                ax.set_ylabel('Count', fontsize=11, fontweight='bold')
                ax.set_title(f'{DATASET_DISPLAY.get(dataset, dataset)} — SC (k={k_val})',
                             fontsize=12, fontweight='bold')
                ax.legend(); ax.grid(True, alpha=0.3, axis='y')
            else:
                ax.text(0.5, 0.5, 'No data yet', ha='center', va='center', color='gray')
                ax.set_title(f'{DATASET_DISPLAY.get(dataset, dataset)} — SC (k={k_val})',
                             fontsize=12, fontweight='bold')
        fig.suptitle(f'Agreement Rate Distribution — {DATASET_DISPLAY.get(dataset, dataset)}',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        out = RESULTS_DIR / f"fig3_agreement_{dataset}.png"
        plt.savefig(out, dpi=300, bbox_inches='tight')
        print(f"  Saved: {out}")
        plt.close()


# ============================================================
# SUMMARY TABLES
# ============================================================
def create_summary_tables(results):
    rows = []
    for dataset in DATASETS:
        for model_key in MODELS_LIST:
            # First find baseline k=1 accuracy for computing delta
            base_data = find_result(results, dataset, model_key, 1)
            base_acc = base_data.get("metrics", {}).get("accuracy_percent") if base_data else None

            for k_val in K_VALUES:
                data = find_result(results, dataset, model_key, k_val)
                if data is None:
                    continue
                m = data.get("metrics", {})
                cs = m.get("component_statistics", {}).get("agreement_rate", {})
                acc = m.get('accuracy_percent', 0.0)

                delta_str = "Baseline"
                if k_val != 1:
                    if base_acc is not None:
                        d = acc - base_acc
                        delta_str = f"+{d:.1f}%" if d >= 0 else f"{d:.1f}%"
                    else:
                        delta_str = "N/A"

                rows.append({
                    "Dataset":           DATASET_DISPLAY.get(dataset, dataset),
                    "Model":             MODEL_DISPLAY.get(model_key, model_key),
                    "Mode":              K_LABELS.get(k_val, f"k={k_val}"),
                    "k":                 k_val,
                    "Accuracy (%)":      f"{acc:.1f}",
                    "Δ vs Baseline":     delta_str,
                    "# Correct":         m.get("total_correct", "?"),
                    "Total":             m.get("total_samples", "?"),
                    "Avg Latency (s)":   f"{m.get('avg_latency_seconds', 0.0):.1f}",
                    "Median Latency (s)":f"{m.get('median_latency_seconds', 0.0):.1f}",
                    "Avg Agreement":     f"{cs.get('mean', 0.0):.3f}",
                })

    if not rows:
        print("  No completed results to tabulate yet.")
        return

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "summary_table.csv"
    txt_path = RESULTS_DIR / "summary_table.txt"
    df.to_csv(csv_path, index=False)

    header = "=" * 130
    body = df.to_string(index=False)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{header}\nSUMMARY TABLE: Multi-Dataset × Multi-Model Self-Consistency Results\n{header}\n{body}\n{header}\n")

    print(f"  Saved: {csv_path}")
    print(f"  Saved: {txt_path}")
    print(f"\n{header}")
    print("SUMMARY TABLE")
    print(header)
    print(body)
    print(header)


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 70)
    print("ANALYZING SPRINT RESULTS (Multi-Dataset)")
    print("=" * 70)

    results = load_all_results()
    print(f"  Loaded {len(results)} result entries")

    print("\n[1] Calibration Curves...")
    create_calibration_figures(results)

    print("\n[2] Pareto Frontiers...")
    create_pareto_figures(results)

    print("\n[3] Agreement Distributions...")
    create_distribution_figures(results)

    print("\n[4] Summary Tables...")
    create_summary_tables(results)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print(f"  All figures + tables in: {RESULTS_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
