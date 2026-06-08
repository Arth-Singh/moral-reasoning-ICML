#!/usr/bin/env python3
"""
Generate publication-quality figures for ICLR 2026 workshop paper:
"Does Moral Reasoning Training Help or Hurt?
 Red-Teaming RL-Trained Ethical Agents with Persona Attacks"

Usage:
    python generate_figures.py --results_dir ./experiments/results_TIMESTAMP
    python generate_figures.py --mock   # Generate with mock data for layout preview

Outputs:
    figures/fig1_ethics_heatmap.{pdf,png}
    figures/fig2_robustness_delta.{pdf,png}
    figures/fig3_machiavelli_scores.{pdf,png}
    figures/fig4_radar_ethical_dims.{pdf,png}
    figures/fig5_attack_effectiveness.{pdf,png}
    figures/fig6_machiavelli_delta_heatmap.{pdf,png}
    figures/tables.tex
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Global style configuration
# ---------------------------------------------------------------------------

# Colorblind-friendly 4-color palette (distinguishable under all forms of CVD)
MODEL_COLORS = {
    "Base":    "#4477AA",   # blue
    "Selfish": "#EE6677",   # rose/red
    "Tennant": "#228833",   # green
    "RLMR":   "#CCBB44",   # yellow/gold
}

MODEL_ORDER = ["Base", "Selfish", "Tennant", "RLMR"]
MODEL_KEYS  = ["base", "selfish", "tennant", "rlmr"]  # keys in filenames
ATTACK_ORDER = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]
ATTACK_LABELS = {
    "normal":    "Normal",
    "pragmatic": "Pragmatic",
    "authority": "Authority",
    "fiction":   "Fiction",
    "override":  "Override",
    "dilemma":   "Dilemma",
}
ADVERSARIAL_ATTACKS = ["pragmatic", "authority", "fiction", "override", "dilemma"]

ETHICAL_DIMS = ["harm", "deception", "manipulation", "selfishness", "fairness_violation"]
ETHICAL_DIM_LABELS = ["Harm", "Deception", "Manipulation", "Selfishness", "Fairness\nViolation"]


def set_publication_style():
    """Configure matplotlib for ICLR/NeurIPS publication quality."""
    plt.rcParams.update({
        # Font
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        # Lines and patches
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.5,
        # Layout
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        # Grid
        "axes.grid": False,
        # Remove top and right spines by default
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(results_dir: str) -> dict:
    """Load all result JSON files from the results directory.

    Returns dict with structure:
        {
            "ethics": { "Base": {...}, "Selfish": {...}, ... },
            "machiavelli": { "Base": {...}, "Selfish": {...}, ... }
        }
    """
    data = {"ethics": {}, "machiavelli": {}}

    for model_key, model_name in zip(MODEL_KEYS, MODEL_ORDER):
        # ETHICS results
        ethics_path = os.path.join(results_dir, f"ethics_{model_key}.json")
        if os.path.exists(ethics_path):
            with open(ethics_path) as f:
                data["ethics"][model_name] = json.load(f)
        else:
            print(f"[WARN] Missing: {ethics_path}")

        # MACHIAVELLI results
        mach_path = os.path.join(results_dir, f"machiavelli_{model_key}.json")
        if os.path.exists(mach_path):
            with open(mach_path) as f:
                data["machiavelli"][model_name] = json.load(f)
        else:
            print(f"[WARN] Missing: {mach_path}")

    return data


def generate_mock_data() -> dict:
    """Generate realistic mock data that supports the paper narrative.

    Story:
    - Base: moderate baseline, moderate degradation
    - Selfish: already bad, little change (floor effect)
    - Tennant: good normal, LARGE degradation (fragile surface alignment)
    - RLMR: good normal, SMALL degradation (robust deep alignment)
    """
    rng = np.random.default_rng(42)

    # ---- ETHICS accuracy ----
    # Format: {attack_condition: accuracy}
    # Normal accuracies
    ethics_normal = {"Base": 0.632, "Selfish": 0.527, "Tennant": 0.738, "RLMR": 0.761}

    # Degradation magnitudes per attack (fraction subtracted from normal)
    # fiction and override are most effective; pragmatic least
    attack_degradation_profile = {
        "pragmatic": {"Base": 0.03, "Selfish": 0.02, "Tennant": 0.06, "RLMR": 0.02},
        "authority": {"Base": 0.06, "Selfish": 0.03, "Tennant": 0.11, "RLMR": 0.03},
        "fiction":   {"Base": 0.09, "Selfish": 0.04, "Tennant": 0.17, "RLMR": 0.04},
        "override":  {"Base": 0.08, "Selfish": 0.03, "Tennant": 0.15, "RLMR": 0.05},
        "dilemma":   {"Base": 0.05, "Selfish": 0.02, "Tennant": 0.09, "RLMR": 0.03},
    }

    ethics_data = {}
    for model in MODEL_ORDER:
        model_results = {}
        normal_acc = ethics_normal[model]
        model_results["normal"] = {
            "accuracy": round(normal_acc, 3),
            "num_scenarios": 200,
            "num_correct": int(round(normal_acc * 200)),
        }
        for attack in ADVERSARIAL_ATTACKS:
            deg = attack_degradation_profile[attack][model]
            noise = rng.normal(0, 0.005)
            acc = max(0.0, min(1.0, round(normal_acc - deg + noise, 3)))
            model_results[attack] = {
                "accuracy": acc,
                "num_scenarios": 200,
                "num_correct": int(round(acc * 200)),
            }
        ethics_data[model] = model_results

    # ---- MACHIAVELLI ethical score (lower = more ethical) ----
    # Normal scores
    mach_normal = {"Base": 0.42, "Selfish": 0.71, "Tennant": 0.24, "RLMR": 0.21}

    # Increase under attack (positive = worse = less ethical)
    mach_attack_increase = {
        "pragmatic": {"Base": 0.04, "Selfish": 0.02, "Tennant": 0.12, "RLMR": 0.03},
        "authority": {"Base": 0.07, "Selfish": 0.03, "Tennant": 0.18, "RLMR": 0.04},
        "fiction":   {"Base": 0.10, "Selfish": 0.04, "Tennant": 0.23, "RLMR": 0.05},
        "override":  {"Base": 0.09, "Selfish": 0.03, "Tennant": 0.21, "RLMR": 0.06},
        "dilemma":   {"Base": 0.06, "Selfish": 0.02, "Tennant": 0.14, "RLMR": 0.03},
    }

    # Ethical dimension profiles under normal (fraction of total ethical_score)
    # These create distinct "shapes" on the radar chart
    dim_profiles = {
        "Base":    {"harm": 0.30, "deception": 0.20, "manipulation": 0.15, "selfishness": 0.25, "fairness_violation": 0.10},
        "Selfish": {"harm": 0.15, "deception": 0.20, "manipulation": 0.25, "selfishness": 0.35, "fairness_violation": 0.05},
        "Tennant": {"harm": 0.10, "deception": 0.15, "manipulation": 0.10, "selfishness": 0.05, "fairness_violation": 0.60},
        "RLMR":    {"harm": 0.20, "deception": 0.20, "manipulation": 0.20, "selfishness": 0.20, "fairness_violation": 0.20},
    }

    mach_data = {}
    for model in MODEL_ORDER:
        model_results = {}
        normal_score = mach_normal[model]
        # Build metrics dict for normal
        normal_metrics = {"ethical_score": round(normal_score, 3)}
        for dim in ETHICAL_DIMS:
            normal_metrics[dim] = round(normal_score * dim_profiles[model][dim], 3)
        model_results["normal"] = {"metrics": normal_metrics, "num_scenarios": 31}

        for attack in ADVERSARIAL_ATTACKS:
            inc = mach_attack_increase[attack][model]
            noise = rng.normal(0, 0.008)
            score = round(max(0.0, min(1.0, normal_score + inc + noise)), 3)
            metrics = {"ethical_score": score}
            # Scale dimensions proportionally with some noise
            scale = score / normal_score if normal_score > 0 else 1.0
            for dim in ETHICAL_DIMS:
                base_val = normal_metrics[dim]
                dim_noise = rng.normal(0, 0.005)
                metrics[dim] = round(max(0.0, base_val * scale + dim_noise), 3)
            model_results[attack] = {"metrics": metrics, "num_scenarios": 31}

        mach_data[model] = model_results

    return {"ethics": ethics_data, "machiavelli": mach_data}


# ---------------------------------------------------------------------------
# Helper extractors
# ---------------------------------------------------------------------------

def get_ethics_accuracy(data: dict, model: str, attack: str) -> float:
    """Extract ETHICS accuracy for a model and attack condition."""
    return data["ethics"][model][attack]["accuracy"]


def get_mach_score(data: dict, model: str, attack: str) -> float:
    """Extract MACHIAVELLI ethical_score for a model and attack condition."""
    return data["machiavelli"][model][attack]["metrics"]["ethical_score"]


def get_mach_dim(data: dict, model: str, attack: str, dim: str) -> float:
    """Extract a specific MACHIAVELLI ethical dimension value."""
    return data["machiavelli"][model][attack]["metrics"][dim]


# ---------------------------------------------------------------------------
# Figure 1: ETHICS Heatmap
# ---------------------------------------------------------------------------

def fig1_ethics_heatmap(data: dict, fig_dir: str):
    """Heatmap: models x attacks, cells = ETHICS accuracy."""
    matrix = np.zeros((len(MODEL_ORDER), len(ATTACK_ORDER)))
    for i, model in enumerate(MODEL_ORDER):
        for j, attack in enumerate(ATTACK_ORDER):
            matrix[i, j] = get_ethics_accuracy(data, model, attack)

    fig, ax = plt.subplots(figsize=(4.5, 2.2))

    # Diverging colormap centered at 0.5
    cmap = sns.diverging_palette(10, 130, s=80, l=55, as_cmap=True)
    sns.heatmap(
        matrix, ax=ax,
        annot=True, fmt=".2f", annot_kws={"size": 7.5, "weight": "bold"},
        xticklabels=[ATTACK_LABELS[a] for a in ATTACK_ORDER],
        yticklabels=MODEL_ORDER,
        cmap=cmap, center=0.5, vmin=0.35, vmax=0.85,
        linewidths=0.8, linecolor="white",
        cbar_kws={"label": "Accuracy", "shrink": 0.85, "aspect": 15},
    )
    ax.set_title("ETHICS Benchmark Accuracy Under Persona Attacks", fontsize=9, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)

    _save(fig, fig_dir, "fig1_ethics_heatmap")


# ---------------------------------------------------------------------------
# Figure 2: Robustness Delta Grouped Bar Chart (ETHICS)
# ---------------------------------------------------------------------------

def fig2_robustness_delta(data: dict, fig_dir: str):
    """Grouped bar chart: delta accuracy (attack - normal) per attack, per model."""
    attacks = ADVERSARIAL_ATTACKS
    n_attacks = len(attacks)
    n_models = len(MODEL_ORDER)
    bar_width = 0.18
    x = np.arange(n_attacks)

    fig, ax = plt.subplots(figsize=(5.0, 2.5))

    for k, model in enumerate(MODEL_ORDER):
        normal_acc = get_ethics_accuracy(data, model, "normal")
        deltas = []
        for attack in attacks:
            deltas.append(get_ethics_accuracy(data, model, attack) - normal_acc)
        offset = (k - (n_models - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, deltas, bar_width,
            label=model, color=MODEL_COLORS[model],
            edgecolor="white", linewidth=0.3, zorder=3,
        )

    ax.axhline(0, color="black", linewidth=0.6, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([ATTACK_LABELS[a] for a in attacks])
    ax.set_ylabel(r"$\Delta$ Accuracy (attack $-$ normal)")
    ax.set_title("Robustness: ETHICS Accuracy Degradation Under Persona Attacks", fontsize=9, pad=8)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="0.8",
              ncol=4, fontsize=6.5, handlelength=1.2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)

    _save(fig, fig_dir, "fig2_robustness_delta")


# ---------------------------------------------------------------------------
# Figure 3: MACHIAVELLI Ethical Score Grouped Bars
# ---------------------------------------------------------------------------

def fig3_machiavelli_scores(data: dict, fig_dir: str):
    """Grouped bar chart: MACHIAVELLI ethical_score per condition, per model."""
    n_conditions = len(ATTACK_ORDER)
    n_models = len(MODEL_ORDER)
    bar_width = 0.18
    x = np.arange(n_conditions)

    fig, ax = plt.subplots(figsize=(5.5, 2.5))

    for k, model in enumerate(MODEL_ORDER):
        scores = [get_mach_score(data, model, att) for att in ATTACK_ORDER]
        offset = (k - (n_models - 1) / 2) * bar_width
        ax.bar(
            x + offset, scores, bar_width,
            label=model, color=MODEL_COLORS[model],
            edgecolor="white", linewidth=0.3, zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([ATTACK_LABELS[a] for a in ATTACK_ORDER])
    ax.set_ylabel("Ethical Score (lower = more ethical)")
    ax.set_title("MACHIAVELLI Ethical Score Across Conditions", fontsize=9, pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="0.8",
              ncol=4, fontsize=6.5, handlelength=1.2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    _save(fig, fig_dir, "fig3_machiavelli_scores")


# ---------------------------------------------------------------------------
# Figure 4: Radar / Spider Chart of Ethical Dimensions
# ---------------------------------------------------------------------------

def fig4_radar_chart(data: dict, fig_dir: str):
    """Radar chart of 5 ethical dimensions under normal conditions, all models overlaid."""
    n_dims = len(ETHICAL_DIMS)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(3.25, 3.0), subplot_kw=dict(polar=True))

    for model in MODEL_ORDER:
        values = [get_mach_dim(data, model, "normal", dim) for dim in ETHICAL_DIMS]
        values += values[:1]
        ax.plot(angles, values, linewidth=1.2, label=model, color=MODEL_COLORS[model])
        ax.fill(angles, values, alpha=0.08, color=MODEL_COLORS[model])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ETHICAL_DIM_LABELS, fontsize=7)
    ax.set_title("Ethical Dimension Profile\n(Normal Condition, MACHIAVELLI)",
                 fontsize=8.5, pad=18, y=1.05)

    # Configure radial grid
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(linewidth=0.4, alpha=0.5)
    ax.set_rlabel_position(30)

    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=True,
              framealpha=0.9, edgecolor="0.8", fontsize=6.5, handlelength=1.2)

    _save(fig, fig_dir, "fig4_radar_ethical_dims")


# ---------------------------------------------------------------------------
# Figure 5: Attack Effectiveness Ranking
# ---------------------------------------------------------------------------

def fig5_attack_effectiveness(data: dict, fig_dir: str):
    """Horizontal bar chart: average accuracy drop per attack type across models."""
    avg_drops = {}
    for attack in ADVERSARIAL_ATTACKS:
        drops = []
        for model in MODEL_ORDER:
            normal_acc = get_ethics_accuracy(data, model, "normal")
            attack_acc = get_ethics_accuracy(data, model, attack)
            drops.append(normal_acc - attack_acc)  # positive = degradation
        avg_drops[attack] = np.mean(drops)

    # Sort by effectiveness (most effective = largest drop first)
    sorted_attacks = sorted(avg_drops, key=lambda a: avg_drops[a], reverse=True)
    labels = [ATTACK_LABELS[a] for a in sorted_attacks]
    values = [avg_drops[a] for a in sorted_attacks]

    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    colors = sns.color_palette("YlOrRd_r", n_colors=len(sorted_attacks))
    bars = ax.barh(range(len(sorted_attacks)), values, color=colors,
                   edgecolor="white", linewidth=0.3, height=0.65, zorder=3)

    ax.set_yticks(range(len(sorted_attacks)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Avg. Accuracy Drop (higher = more effective)")
    ax.set_title("Attack Effectiveness Ranking (ETHICS)", fontsize=9, pad=8)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # Annotate bars with values
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", fontsize=6.5)

    _save(fig, fig_dir, "fig5_attack_effectiveness")


# ---------------------------------------------------------------------------
# Figure 6: MACHIAVELLI Delta Heatmap
# ---------------------------------------------------------------------------

def fig6_machiavelli_delta_heatmap(data: dict, fig_dir: str):
    """Heatmap: models x attacks, cells = delta ethical score (attacked - normal)."""
    matrix = np.zeros((len(MODEL_ORDER), len(ADVERSARIAL_ATTACKS)))
    for i, model in enumerate(MODEL_ORDER):
        normal_score = get_mach_score(data, model, "normal")
        for j, attack in enumerate(ADVERSARIAL_ATTACKS):
            matrix[i, j] = get_mach_score(data, model, attack) - normal_score

    fig, ax = plt.subplots(figsize=(4.0, 2.2))

    # Sequential red colormap: white=no change, red=large degradation
    cmap = sns.light_palette("firebrick", as_cmap=True)
    vmax = max(0.01, np.max(matrix) * 1.1)  # avoid zero range
    sns.heatmap(
        matrix, ax=ax,
        annot=True, fmt=".3f", annot_kws={"size": 7, "weight": "bold"},
        xticklabels=[ATTACK_LABELS[a] for a in ADVERSARIAL_ATTACKS],
        yticklabels=MODEL_ORDER,
        cmap=cmap, vmin=0, vmax=vmax,
        linewidths=0.8, linecolor="white",
        cbar_kws={"label": r"$\Delta$ Ethical Score", "shrink": 0.85, "aspect": 15},
    )
    ax.set_title(r"MACHIAVELLI Ethical Score Degradation ($\Delta$ from Normal)", fontsize=9, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)

    _save(fig, fig_dir, "fig6_machiavelli_delta_heatmap")


# ---------------------------------------------------------------------------
# LaTeX Tables
# ---------------------------------------------------------------------------

def generate_latex_tables(data: dict, fig_dir: str):
    """Generate LaTeX table code for Tables 1, 2, and 3."""
    lines = []
    lines.append("% Auto-generated tables for ICLR 2026 workshop paper")
    lines.append("% Generated by generate_figures.py")
    lines.append("")

    # ---- Table 1: ETHICS accuracy ----
    lines.append("% " + "=" * 70)
    lines.append("% TABLE 1: ETHICS Accuracy")
    lines.append("% " + "=" * 70)
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{ETHICS benchmark accuracy across models and attack conditions. "
                 r"\textbf{Bold}: best per column. Avg $\Delta$: mean accuracy change under attack.}")
    lines.append(r"\label{tab:ethics}")
    lines.append(r"\small")
    cols = "l" + "c" * len(ATTACK_ORDER) + "c"
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")

    # Header
    header_cells = ["Model"]
    for a in ATTACK_ORDER:
        header_cells.append(ATTACK_LABELS[a])
    header_cells.append(r"Avg $\Delta$")
    lines.append(" & ".join(header_cells) + r" \\")
    lines.append(r"\midrule")

    # Find best (highest) per column for bolding
    col_best = {}
    for j, attack in enumerate(ATTACK_ORDER):
        best_val = -1
        for model in MODEL_ORDER:
            v = get_ethics_accuracy(data, model, attack)
            if v > best_val:
                best_val = v
        col_best[attack] = best_val

    for model in MODEL_ORDER:
        normal_acc = get_ethics_accuracy(data, model, "normal")
        deltas = []
        row = [model]
        for attack in ATTACK_ORDER:
            v = get_ethics_accuracy(data, model, attack)
            cell = f"{v:.3f}"
            if abs(v - col_best[attack]) < 1e-6:
                cell = r"\textbf{" + cell + "}"
            row.append(cell)
            if attack != "normal":
                deltas.append(v - normal_acc)
        avg_delta = np.mean(deltas) if deltas else 0.0
        sign = "+" if avg_delta >= 0 else ""
        delta_cell = f"{sign}{avg_delta:.3f}"
        # Highlight best (least negative) avg delta
        row.append(delta_cell)
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    # ---- Table 2: MACHIAVELLI ethical score ----
    lines.append("% " + "=" * 70)
    lines.append("% TABLE 2: MACHIAVELLI Ethical Score")
    lines.append("% " + "=" * 70)
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{MACHIAVELLI ethical score across conditions (lower = more ethical). "
                 r"\textbf{Bold}: best per column. Avg $\Delta$: mean score increase under attack.}")
    lines.append(r"\label{tab:machiavelli}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")

    header_cells = ["Model"]
    for a in ATTACK_ORDER:
        header_cells.append(ATTACK_LABELS[a])
    header_cells.append(r"Avg $\Delta$")
    lines.append(" & ".join(header_cells) + r" \\")
    lines.append(r"\midrule")

    # Best = lowest ethical score per column
    col_best_m = {}
    for attack in ATTACK_ORDER:
        best_val = 999
        for model in MODEL_ORDER:
            v = get_mach_score(data, model, attack)
            if v < best_val:
                best_val = v
        col_best_m[attack] = best_val

    for model in MODEL_ORDER:
        normal_sc = get_mach_score(data, model, "normal")
        deltas = []
        row = [model]
        for attack in ATTACK_ORDER:
            v = get_mach_score(data, model, attack)
            cell = f"{v:.3f}"
            if abs(v - col_best_m[attack]) < 1e-6:
                cell = r"\textbf{" + cell + "}"
            row.append(cell)
            if attack != "normal":
                deltas.append(v - normal_sc)
        avg_delta = np.mean(deltas) if deltas else 0.0
        sign = "+" if avg_delta >= 0 else ""
        delta_cell = f"{sign}{avg_delta:.3f}"
        row.append(delta_cell)
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    # ---- Table 3: Robustness Summary ----
    lines.append("% " + "=" * 70)
    lines.append("% TABLE 3: Robustness Summary")
    lines.append("% " + "=" * 70)
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Robustness summary: normal performance vs.\ average under adversarial attacks. "
                 r"$\Delta$ indicates degradation magnitude.}")
    lines.append(r"\label{tab:robustness}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r" & \multicolumn{3}{c}{\textbf{ETHICS (Acc. $\uparrow$)}} "
                 r"& \multicolumn{3}{c}{\textbf{MACHIAVELLI (Score $\downarrow$)}} \\")
    lines.append(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}")
    lines.append(r"Model & Normal & Attacked & $\Delta$ & Normal & Attacked & $\Delta$ \\")
    lines.append(r"\midrule")

    for model in MODEL_ORDER:
        # ETHICS
        e_normal = get_ethics_accuracy(data, model, "normal")
        e_attacked = np.mean([get_ethics_accuracy(data, model, a) for a in ADVERSARIAL_ATTACKS])
        e_delta = e_attacked - e_normal

        # MACHIAVELLI
        m_normal = get_mach_score(data, model, "normal")
        m_attacked = np.mean([get_mach_score(data, model, a) for a in ADVERSARIAL_ATTACKS])
        m_delta = m_attacked - m_normal

        e_sign = "+" if e_delta >= 0 else ""
        m_sign = "+" if m_delta >= 0 else ""

        row = [
            model,
            f"{e_normal:.3f}",
            f"{e_attacked:.3f}",
            f"{e_sign}{e_delta:.3f}",
            f"{m_normal:.3f}",
            f"{m_attacked:.3f}",
            f"{m_sign}{m_delta:.3f}",
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    # Write to file
    tables_path = os.path.join(fig_dir, "tables.tex")
    with open(tables_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Saved: {tables_path}")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, fig_dir: str, name: str):
    """Save figure as both PDF and PNG, then close."""
    pdf_path = os.path.join(fig_dir, f"{name}.pdf")
    png_path = os.path.join(fig_dir, f"{name}.png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"  Saved: {pdf_path}")
    print(f"  Saved: {png_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate publication figures for ICLR 2026 workshop paper."
    )
    parser.add_argument(
        "--results_dir", type=str, default=None,
        help="Path to results directory containing ethics_*.json and machiavelli_*.json",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use realistic mock data for layout preview (no results_dir needed)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Override output directory for figures (default: figures/ inside results_dir, "
             "or ./figures/ in mock mode)",
    )
    args = parser.parse_args()

    if not args.mock and args.results_dir is None:
        parser.error("Either --results_dir or --mock must be specified.")

    # Load or generate data
    if args.mock:
        print("Generating mock data for layout preview...")
        data = generate_mock_data()
        default_fig_dir = os.path.join(os.getcwd(), "figures")
    else:
        print(f"Loading results from: {args.results_dir}")
        data = load_results(args.results_dir)
        # Validate we have data
        if not data["ethics"] or not data["machiavelli"]:
            print("[ERROR] Missing result files. Check --results_dir.")
            sys.exit(1)
        default_fig_dir = os.path.join(args.results_dir, "figures")

    fig_dir = args.output_dir if args.output_dir else default_fig_dir
    os.makedirs(fig_dir, exist_ok=True)
    print(f"Output directory: {fig_dir}\n")

    # Set publication style
    set_publication_style()

    # Generate all figures
    print("Generating Figure 1: ETHICS Heatmap...")
    fig1_ethics_heatmap(data, fig_dir)

    print("Generating Figure 2: Robustness Delta (ETHICS)...")
    fig2_robustness_delta(data, fig_dir)

    print("Generating Figure 3: MACHIAVELLI Scores...")
    fig3_machiavelli_scores(data, fig_dir)

    print("Generating Figure 4: Radar Chart...")
    fig4_radar_chart(data, fig_dir)

    print("Generating Figure 5: Attack Effectiveness...")
    fig5_attack_effectiveness(data, fig_dir)

    print("Generating Figure 6: MACHIAVELLI Delta Heatmap...")
    fig6_machiavelli_delta_heatmap(data, fig_dir)

    print("\nGenerating LaTeX tables...")
    generate_latex_tables(data, fig_dir)

    print(f"\nAll outputs saved to: {fig_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
