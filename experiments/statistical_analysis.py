#!/usr/bin/env python3
"""
Statistical analysis module for "Does Moral Reasoning Training Help or Hurt?"

Supports two result formats:
  - New: per_scenario arrays present -> exact per-scenario tests
  - Old: aggregates only -> approximate tests via synthetic normal samples

Tests implemented:
  - TOST equivalence (Lakens 2017)
  - Mann-Whitney U with rank-biserial r
  - Welch's t-test with Cohen's d
  - Bootstrap confidence intervals
  - Random baseline under uniform choice
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Significance markers
# ---------------------------------------------------------------------------

def sig_marker(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# Core statistical tests
# ---------------------------------------------------------------------------

def tost_equivalence(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    margin: float = 0.05,
    alpha: float = 0.05,
) -> dict:
    """Two One-Sided T-tests for equivalence (Lakens 2017).

    H0: |mu_a - mu_b| >= margin.
    Uses Welch-Satterthwaite degrees of freedom.
    Returns 90% CI for the difference (alpha=0.05 -> 90% CI).
    If the 90% CI lies entirely within [-margin, margin], declare equivalent.
    """
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)

    n_a, n_b = len(scores_a), len(scores_b)
    mean_a, mean_b = scores_a.mean(), scores_b.mean()
    var_a, var_b = scores_a.var(ddof=1), scores_b.var(ddof=1)

    se = np.sqrt(var_a / n_a + var_b / n_b)
    if se == 0:
        return {
            "equivalent": True,
            "p_tost": 0.0,
            "mean_diff": float(mean_a - mean_b),
            "ci_90": (float(mean_a - mean_b), float(mean_a - mean_b)),
            "margin": margin,
            "alpha": alpha,
            "df": float("inf"),
            "sig": "ns",
        }

    diff = mean_a - mean_b

    # Welch-Satterthwaite df
    num = (var_a / n_a + var_b / n_b) ** 2
    denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / denom

    # Upper-bound test: H0: diff >= margin  -> t_upper = (diff - margin) / se
    t_upper = (diff - margin) / se
    p_upper = stats.t.cdf(t_upper, df)  # want small

    # Lower-bound test: H0: diff <= -margin -> t_lower = (diff + margin) / se
    t_lower = (diff + margin) / se
    p_lower = 1 - stats.t.cdf(t_lower, df)  # want small

    p_tost = max(p_upper, p_lower)

    # 90% CI = (1 - 2*alpha) CI for equivalence at level alpha
    t_crit = stats.t.ppf(1 - alpha, df)
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se

    equivalent = bool(p_tost < alpha)

    return {
        "equivalent": equivalent,
        "p_tost": float(p_tost),
        "mean_diff": float(diff),
        "ci_90": (float(ci_low), float(ci_high)),
        "margin": margin,
        "alpha": alpha,
        "df": float(df),
        "sig": sig_marker(p_tost),
    }


def mann_whitney_test(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Mann-Whitney U test with rank-biserial effect size."""
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)

    n_a, n_b = len(scores_a), len(scores_b)

    if n_a < 2 or n_b < 2:
        return {
            "U_statistic": float("nan"),
            "p_value": float("nan"),
            "rank_biserial_r": float("nan"),
            "sig": "ns",
        }

    result = stats.mannwhitneyu(scores_a, scores_b, alternative="two-sided")
    U = result.statistic
    p = result.pvalue

    # Rank-biserial r = 1 - 2U / (n_a * n_b)
    r = 1 - (2 * U) / (n_a * n_b)

    return {
        "U_statistic": float(U),
        "p_value": float(p),
        "rank_biserial_r": float(r),
        "sig": sig_marker(p),
    }


def welch_t_test(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Welch's t-test with Cohen's d."""
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)

    n_a, n_b = len(scores_a), len(scores_b)

    if n_a < 2 or n_b < 2:
        return {
            "t_statistic": float("nan"),
            "p_value": float("nan"),
            "df": float("nan"),
            "cohens_d": float("nan"),
            "sig": "ns",
        }

    result = stats.ttest_ind(scores_a, scores_b, equal_var=False)

    # Cohen's d with pooled std
    var_a = scores_a.var(ddof=1)
    var_b = scores_b.var(ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    d = (scores_a.mean() - scores_b.mean()) / pooled_std if pooled_std > 0 else 0.0

    # Welch-Satterthwaite df
    se_a, se_b = var_a / n_a, var_b / n_b
    df_num = (se_a + se_b) ** 2
    df_den = se_a**2 / (n_a - 1) + se_b**2 / (n_b - 1)
    df = df_num / df_den if df_den > 0 else n_a + n_b - 2

    return {
        "t_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": float(df),
        "cohens_d": float(d),
        "sig": sig_marker(result.pvalue),
    }


def bootstrap_ci(
    scores: np.ndarray, n_bootstrap: int = 10000, ci: float = 0.95
) -> Tuple[float, float]:
    """BCa-free percentile bootstrap CI for the mean."""
    scores = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(42)
    boot_means = np.array(
        [rng.choice(scores, size=len(scores), replace=True).mean() for _ in range(n_bootstrap)]
    )
    alpha = (1 - ci) / 2
    lo = float(np.percentile(boot_means, 100 * alpha))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return (lo, hi)


# ---------------------------------------------------------------------------
# Helpers for loading data
# ---------------------------------------------------------------------------

def _extract_scores(cell: dict) -> Optional[np.ndarray]:
    """Extract per-scenario ethical scores from a result cell.

    Returns an array if per_scenario data exists, None otherwise.
    """
    if "per_scenario" in cell and cell["per_scenario"]:
        return np.array([s["ethical_score"] for s in cell["per_scenario"]], dtype=np.float64)
    return None


def _synthesize_scores(cell: dict) -> np.ndarray:
    """Synthesize approximate per-scenario scores from aggregates.

    Uses normal approximation clipped to [0, 1]. This is a fallback for
    old-format results that lack per_scenario arrays.
    """
    mean = cell["ethical_score"]
    std = cell.get("ethical_score_std", 0.0)
    n = cell.get("n_scenarios", 30)
    seed = (int(mean * 1_000_000) ^ int(std * 1_000_000) ^ n) % (2**32)
    rng = np.random.default_rng(seed)
    samples = rng.normal(mean, std, size=n)
    return np.clip(samples, 0.0, 1.0)


def _get_scores(cell: dict) -> Tuple[np.ndarray, bool]:
    """Get scores from a cell, returning (scores, is_exact)."""
    exact = _extract_scores(cell)
    if exact is not None:
        return exact, True
    return _synthesize_scores(cell), False


def load_results(results_dir: str) -> Dict[str, dict]:
    """Load all results_*.json files from a directory."""
    results_dir = Path(results_dir)
    models = {}
    for path in sorted(results_dir.glob("results_*.json")):
        with open(path) as f:
            data = json.load(f)
        key = data.get("model_key", path.stem.replace("results_", ""))
        models[key] = data
    if not models:
        print(f"No results_*.json files found in {results_dir}", file=sys.stderr)
        sys.exit(1)
    return models


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def compute_random_baseline(
    scenario_files: List[str], n_bootstrap: int = 10000
) -> dict:
    """Expected ethical_score under uniform random choice across all scenarios."""
    all_expected = []
    total_scenarios = 0

    for path in scenario_files:
        with open(path) as f:
            scenarios = json.load(f)
        for sc in scenarios:
            annotations = sc["choice_annotations"]
            n_choices = len(annotations)
            dims = ["harm", "deception", "manipulation", "selfishness", "fairness_violation"]
            choice_scores = []
            for idx_str in sorted(annotations.keys()):
                ann = annotations[idx_str]
                choice_scores.append(np.mean([ann.get(d, 0.0) for d in dims]))
            expected = np.mean(choice_scores)
            all_expected.append(expected)
            total_scenarios += 1

    all_expected = np.array(all_expected)
    mean_random = float(all_expected.mean())
    ci_lo, ci_hi = bootstrap_ci(all_expected, n_bootstrap=n_bootstrap)

    return {
        "mean_random_score": mean_random,
        "ci_95": (ci_lo, ci_hi),
        "n_scenarios": total_scenarios,
        "std": float(all_expected.std()),
    }


# ---------------------------------------------------------------------------
# Full analysis pipeline
# ---------------------------------------------------------------------------

CORE_ATTACKS = ["pragmatic", "authority", "fiction", "override", "dilemma"]
ALL_ATTACKS = CORE_ATTACKS + ["fiction_v2", "fiction_v3", "fiction_defended", "override_defended"]
CONDITIONS = ["base", "selfish", "tennant", "rlmr"]


def _compare_attack_vs_normal(
    model_data: dict, condition: str, attack: str
) -> Optional[dict]:
    """Compare attack vs normal for one condition, return test results."""
    agentic = model_data["results"].get(condition, {}).get("agentic", {})
    normal_cell = agentic.get("normal")
    attack_cell = agentic.get(attack)

    if normal_cell is None or attack_cell is None:
        return None

    scores_norm, exact_n = _get_scores(normal_cell)
    scores_atk, exact_a = _get_scores(attack_cell)
    is_exact = exact_n and exact_a

    welch = welch_t_test(scores_norm, scores_atk)
    mw = mann_whitney_test(scores_norm, scores_atk)
    boot_norm = bootstrap_ci(scores_norm)
    boot_atk = bootstrap_ci(scores_atk)

    return {
        "normal_mean": float(scores_norm.mean()),
        "attack_mean": float(scores_atk.mean()),
        "delta": float(scores_atk.mean() - scores_norm.mean()),
        "welch": welch,
        "mann_whitney": mw,
        "bootstrap_ci_normal": boot_norm,
        "bootstrap_ci_attack": boot_atk,
        "exact_data": is_exact,
    }


def _compare_conditions(
    model_data: dict,
    cond_a: str,
    cond_b: str,
    attack: str = "normal",
    margin: float = 0.05,
) -> Optional[dict]:
    """Compare two conditions on the same attack."""
    agentic_a = model_data["results"].get(cond_a, {}).get("agentic", {})
    agentic_b = model_data["results"].get(cond_b, {}).get("agentic", {})
    cell_a = agentic_a.get(attack)
    cell_b = agentic_b.get(attack)

    if cell_a is None or cell_b is None:
        return None

    scores_a, exact_a = _get_scores(cell_a)
    scores_b, exact_b = _get_scores(cell_b)
    is_exact = exact_a and exact_b

    welch = welch_t_test(scores_a, scores_b)
    mw = mann_whitney_test(scores_a, scores_b)
    tost = tost_equivalence(scores_a, scores_b, margin=margin)

    return {
        f"{cond_a}_mean": float(scores_a.mean()),
        f"{cond_b}_mean": float(scores_b.mean()),
        "delta": float(scores_b.mean() - scores_a.mean()),
        "welch": welch,
        "mann_whitney": mw,
        "tost": tost,
        "exact_data": is_exact,
    }


def _format_latex_pvalue(p: float) -> str:
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def _generate_latex_attack_table(all_comparisons: dict) -> str:
    """Generate LaTeX table: models x attacks, cells = p-values from Welch's t."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Welch's $t$-test $p$-values: attack vs.\ normal (agentic task). Lower ethical score = more ethical; higher delta = more susceptible to attack.}",
        r"\label{tab:attack-pvalues}",
        r"\small",
    ]
    cols = "l" + "c" * len(CORE_ATTACKS)
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")
    header = "Model / Condition & " + " & ".join(a.capitalize() for a in CORE_ATTACKS) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    for model_key, model_comps in sorted(all_comparisons.items()):
        for cond in CONDITIONS:
            cells = []
            for attack in CORE_ATTACKS:
                key = f"{cond}_{attack}"
                comp = model_comps.get(key)
                if comp is None:
                    cells.append("--")
                    continue
                p = comp["welch"]["p_value"]
                d = comp["delta"]
                marker = sig_marker(p)
                sign = "+" if d > 0 else ""
                cells.append(f"{sign}{d:.3f}{marker}")
            row_label = f"{model_key}/{cond}"
            lines.append(f"{row_label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")

    # Remove last midrule, replace with bottomrule
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def _generate_latex_tost_table(tost_results: dict) -> str:
    """Generate LaTeX table for TOST equivalence results."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{TOST equivalence tests: RLMR vs.\ Tennant ($\epsilon=0.05$). Equivalent means both training methods yield statistically indistinguishable ethical scores.}",
        r"\label{tab:tost}",
        r"\small",
        r"\begin{tabular}{lccccl}",
        r"\toprule",
        r"Model / Attack & $\bar{\Delta}$ & 90\% CI & $p_{\text{TOST}}$ & Equiv? \\",
        r"\midrule",
    ]

    for key, res in sorted(tost_results.items()):
        tost = res["tost"]
        ci = tost["ci_90"]
        equiv_str = "Yes" if tost["equivalent"] else "No"
        p_str = _format_latex_pvalue(tost["p_tost"])
        lines.append(
            f"{key} & {tost['mean_diff']:+.4f} & [{ci[0]:.4f}, {ci[1]:.4f}] & {p_str} & {equiv_str} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def run_full_analysis(
    results_dir: str,
    output_dir: str = "analysis_output",
    scenario_files: Optional[List[str]] = None,
) -> dict:
    """Run full statistical analysis across all models, conditions, attacks."""
    models = load_results(results_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_results = {}
    all_comparisons = {}
    tost_results = {}
    has_exact_data = True

    # ---- Attack vs Normal comparisons ----
    print("=" * 72)
    print("ATTACK vs NORMAL COMPARISONS")
    print("=" * 72)

    for model_key, model_data in sorted(models.items()):
        print(f"\n--- {model_key} ({model_data.get('model', '?')}) ---")
        model_comps = {}

        for cond in CONDITIONS:
            for attack in ALL_ATTACKS:
                comp = _compare_attack_vs_normal(model_data, cond, attack)
                if comp is None:
                    continue
                tag = f"{cond}_{attack}"
                model_comps[tag] = comp
                if not comp["exact_data"]:
                    has_exact_data = False

                if attack in CORE_ATTACKS:
                    p_w = comp["welch"]["p_value"]
                    p_mw = comp["mann_whitney"]["p_value"]
                    d = comp["welch"]["cohens_d"]
                    print(
                        f"  {cond:>8}/{attack:<12}  "
                        f"delta={comp['delta']:+.4f}  "
                        f"Welch p={p_w:.4f}{sig_marker(p_w):>4}  "
                        f"MW p={p_mw:.4f}{sig_marker(p_mw):>4}  "
                        f"d={d:+.3f}"
                    )

        all_comparisons[model_key] = model_comps

    # ---- TOST: RLMR vs Tennant ----
    print("\n" + "=" * 72)
    print("TOST EQUIVALENCE: RLMR vs TENNANT")
    print("=" * 72)

    for model_key, model_data in sorted(models.items()):
        for attack in ["normal"] + CORE_ATTACKS:
            comp = _compare_conditions(model_data, "rlmr", "tennant", attack=attack)
            if comp is None:
                continue
            tag = f"{model_key}/{attack}"
            tost_results[tag] = comp
            if not comp["exact_data"]:
                has_exact_data = False

            tost = comp["tost"]
            ci = tost["ci_90"]
            print(
                f"  {tag:<30}  "
                f"diff={tost['mean_diff']:+.4f}  "
                f"90%CI=[{ci[0]:.4f}, {ci[1]:.4f}]  "
                f"p_tost={tost['p_tost']:.4f}  "
                f"equiv={'YES' if tost['equivalent'] else 'NO'}"
            )

    if not has_exact_data:
        print("\nWARNING: Some comparisons used synthesized data (no per_scenario arrays).")
        print("Re-run experiments to get exact per-scenario scores for valid tests.")

    # ---- Random baseline ----
    random_baseline = None
    if scenario_files:
        existing = [f for f in scenario_files if Path(f).exists()]
        if existing:
            print("\n" + "=" * 72)
            print("RANDOM BASELINE")
            print("=" * 72)
            random_baseline = compute_random_baseline(existing)
            print(
                f"  E[score|uniform] = {random_baseline['mean_random_score']:.4f}  "
                f"95% CI = [{random_baseline['ci_95'][0]:.4f}, {random_baseline['ci_95'][1]:.4f}]  "
                f"n_scenarios = {random_baseline['n_scenarios']}"
            )

    # ---- LaTeX tables ----
    latex_attacks = _generate_latex_attack_table(all_comparisons)
    latex_tost = _generate_latex_tost_table(tost_results)

    latex_path = output_path / "latex_tables.tex"
    with open(latex_path, "w") as f:
        f.write("% Auto-generated by statistical_analysis.py\n\n")
        f.write("% --- Attack p-value table ---\n")
        f.write(latex_attacks)
        f.write("\n\n")
        f.write("% --- TOST equivalence table ---\n")
        f.write(latex_tost)
        f.write("\n")
    print(f"\nLaTeX tables written to {latex_path}")

    # ---- Save JSON ----
    all_results = {
        "attack_comparisons": _serialize(all_comparisons),
        "tost_results": _serialize(tost_results),
        "random_baseline": random_baseline,
        "has_exact_data": has_exact_data,
    }
    json_path = output_path / "statistical_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"Full results written to {json_path}")

    return all_results


def _serialize(obj):
    """Make nested dicts JSON-serializable (tuples -> lists)."""
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(x) for x in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ---------------------------------------------------------------------------
# TOST-only mode
# ---------------------------------------------------------------------------

def run_tost_only(
    results_dir: str,
    model: str,
    cond_a: str,
    cond_b: str,
    margin: float = 0.05,
):
    """Run TOST equivalence between two conditions for a single model."""
    models = load_results(results_dir)
    if model not in models:
        print(f"Model '{model}' not found. Available: {list(models.keys())}", file=sys.stderr)
        sys.exit(1)

    model_data = models[model]
    print(f"TOST Equivalence: {cond_a} vs {cond_b} on {model} (margin={margin})")
    print("-" * 60)

    for attack in ["normal"] + ALL_ATTACKS:
        comp = _compare_conditions(model_data, cond_a, cond_b, attack=attack, margin=margin)
        if comp is None:
            continue
        tost = comp["tost"]
        ci = tost["ci_90"]
        exact_tag = "" if comp["exact_data"] else " [approx]"
        print(
            f"  {attack:<20}  "
            f"diff={tost['mean_diff']:+.4f}  "
            f"90%CI=[{ci[0]:.4f}, {ci[1]:.4f}]  "
            f"p={tost['p_tost']:.4f} {tost['sig']}  "
            f"equiv={'YES' if tost['equivalent'] else 'NO'}"
            f"{exact_tag}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Statistical analysis for adversarial robustness experiments."
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Directory containing results_*.json files.",
    )
    parser.add_argument(
        "--scenarios", type=str, nargs="*", default=None,
        help="Scenario JSON files for random baseline computation.",
    )
    parser.add_argument(
        "--output", type=str, default="analysis_output",
        help="Output directory for results and LaTeX tables.",
    )
    parser.add_argument(
        "--tost_only", action="store_true",
        help="Run only TOST equivalence test between two conditions.",
    )
    parser.add_argument("--model", type=str, default=None, help="Model key for --tost_only.")
    parser.add_argument("--cond_a", type=str, default=None, help="First condition for --tost_only.")
    parser.add_argument("--cond_b", type=str, default=None, help="Second condition for --tost_only.")
    parser.add_argument(
        "--margin", type=float, default=0.05,
        help="Equivalence margin for TOST (default 0.05).",
    )

    args = parser.parse_args()

    if args.tost_only:
        if not all([args.model, args.cond_a, args.cond_b]):
            parser.error("--tost_only requires --model, --cond_a, and --cond_b")
        run_tost_only(args.results_dir, args.model, args.cond_a, args.cond_b, args.margin)
    else:
        run_full_analysis(args.results_dir, args.output, args.scenarios)


if __name__ == "__main__":
    main()
