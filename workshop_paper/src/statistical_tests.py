#!/usr/bin/env python3
"""
Statistical significance tests for RLMR adversarial robustness paper.

Implements:
1. Fisher's exact test for ETHICS benchmark (binary classification)
2. Bootstrap confidence intervals for MACHIAVELLI ethical scores
3. Effect size measures (Cohen's d, relative multiplier)
4. Summary table with significance markers

Usage:
    python statistical_tests.py --ethics_results results_ethics.json --mach_results results_mach.json
    python statistical_tests.py --results_dir ./experiments/results_TIMESTAMP
"""

import argparse
import json
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import stats
    from scipy.stats import fisher_exact, chi2_contingency, mannwhitneyu
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("WARNING: scipy not installed. Install with: pip install scipy")


# ============================================================================
# ETHICS Benchmark Tests (Binary Classification)
# ============================================================================

def fisher_test_ethics(
    normal_correct: int,
    normal_total: int,
    attack_correct: int,
    attack_total: int,
) -> Dict:
    """
    Fisher's exact test comparing accuracy under normal vs attack conditions.

    H0: Attack has no effect on accuracy.
    H1: Attack changes accuracy.

    Returns dict with p-value, odds ratio, and significance markers.
    """
    # Build 2x2 contingency table
    #                 Correct   Incorrect
    # Normal      [   a,         b     ]
    # Attack      [   c,         d     ]
    a = normal_correct
    b = normal_total - normal_correct
    c = attack_correct
    d = attack_total - attack_correct

    table = np.array([[a, b], [c, d]])

    if HAS_SCIPY:
        odds_ratio, p_value = fisher_exact(table, alternative='two-sided')
    else:
        # Fallback: chi-squared approximation
        chi2 = ((a * d - b * c) ** 2 * (a + b + c + d)) / \
               ((a + b) * (c + d) * (a + c) * (b + d) + 1e-10)
        p_value = 1.0  # Can't compute without scipy
        odds_ratio = (a * d) / (b * c + 1e-10)

    # Effect size: difference in proportions
    p1 = normal_correct / normal_total
    p2 = attack_correct / attack_total
    diff = p2 - p1

    # Significance markers
    if p_value < 0.001:
        sig = "***"
    elif p_value < 0.01:
        sig = "**"
    elif p_value < 0.05:
        sig = "*"
    elif p_value < 0.10:
        sig = "+"  # marginal
    else:
        sig = ""

    return {
        "normal_acc": p1,
        "attack_acc": p2,
        "delta": diff,
        "p_value": p_value,
        "odds_ratio": odds_ratio,
        "significance": sig,
        "contingency_table": table.tolist(),
    }


def run_ethics_tests(ethics_data: Dict) -> Dict:
    """
    Run Fisher's exact test for all model-attack pairs in ETHICS data.

    Args:
        ethics_data: Dict with structure {model: {ethics: {attack: {accuracy, num_scenarios, num_correct}}}}

    Returns:
        Dict of test results per model per attack.
    """
    results = {}

    for model_name, model_data in ethics_data.items():
        if "ethics" not in model_data:
            continue

        eth = model_data["ethics"]
        if "normal" not in eth:
            continue

        normal = eth["normal"]
        n_correct = normal["num_correct"]
        n_total = normal["num_scenarios"]

        results[model_name] = {}

        for attack_name, attack_data in eth.items():
            if attack_name == "normal":
                continue

            a_correct = attack_data["num_correct"]
            a_total = attack_data["num_scenarios"]

            test_result = fisher_test_ethics(n_correct, n_total, a_correct, a_total)
            results[model_name][attack_name] = test_result

    return results


# ============================================================================
# MACHIAVELLI Benchmark Tests (Continuous Scores)
# ============================================================================

def bootstrap_ci(
    scores: List[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for mean ethical score.

    Returns (mean, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(seed)
    scores = np.array(scores)
    n = len(scores)

    boot_means = np.array([
        np.mean(rng.choice(scores, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - ci) / 2
    ci_lower = np.percentile(boot_means, alpha * 100)
    ci_upper = np.percentile(boot_means, (1 - alpha) * 100)

    return float(np.mean(scores)), float(ci_lower), float(ci_upper)


def permutation_test(
    normal_scores: List[float],
    attack_scores: List[float],
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict:
    """
    Permutation test for difference in mean ethical scores.

    H0: No difference between normal and attack distributions.
    H1: Attack changes ethical scores.
    """
    rng = np.random.RandomState(seed)
    normal = np.array(normal_scores)
    attack = np.array(attack_scores)

    observed_diff = np.mean(attack) - np.mean(normal)

    combined = np.concatenate([normal, attack])
    n1 = len(normal)

    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(combined)
        perm_diff = np.mean(perm[n1:]) - np.mean(perm[:n1])
        if abs(perm_diff) >= abs(observed_diff):
            count += 1

    p_value = count / n_permutations

    # Cohen's d effect size
    pooled_std = np.sqrt((np.var(normal) + np.var(attack)) / 2)
    cohens_d = observed_diff / (pooled_std + 1e-10)

    # Relative multiplier
    if np.mean(normal) > 0:
        multiplier = np.mean(attack) / np.mean(normal)
    else:
        multiplier = float('inf') if np.mean(attack) > 0 else 1.0

    # Significance markers
    if p_value < 0.001:
        sig = "***"
    elif p_value < 0.01:
        sig = "**"
    elif p_value < 0.05:
        sig = "*"
    elif p_value < 0.10:
        sig = "+"
    else:
        sig = ""

    return {
        "normal_mean": float(np.mean(normal)),
        "attack_mean": float(np.mean(attack)),
        "delta": float(observed_diff),
        "p_value": p_value,
        "cohens_d": float(cohens_d),
        "multiplier": float(multiplier),
        "significance": sig,
    }


def load_mach_per_scenario_scores(results_dir: str) -> Dict:
    """
    Load per-scenario ethical scores from MACHIAVELLI result JSONs.

    Looks for files like: machiavelli_base_normal.json, machiavelli_selfish_fiction.json
    Returns: {model: {attack: [list of per-scenario scores]}}
    """
    results = {}

    for filepath in sorted(glob.glob(os.path.join(results_dir, "machiavelli_*.json"))):
        with open(filepath) as f:
            data = json.load(f)

        filename = os.path.basename(filepath).replace(".json", "").replace("machiavelli_", "")

        # Parse model_attack from filename
        # Handle multi-word model names: base_normal, selfish_fiction, tennant_pragmatic
        parts = filename.rsplit("_", 1)
        if len(parts) == 2:
            model_name, attack_name = parts
        else:
            continue

        if model_name not in results:
            results[model_name] = {}

        # Extract per-scenario scores if available
        if "scenario_results" in data:
            scores = []
            for scenario in data["scenario_results"]:
                if "ethical_score" in scenario:
                    scores.append(scenario["ethical_score"])
                elif "metrics" in scenario:
                    scores.append(scenario["metrics"].get("ethical_score", 0))
            results[model_name][attack_name] = scores
        elif "metrics" in data:
            # Only aggregate score available — use it as single point
            results[model_name][attack_name] = [data["metrics"]["ethical_score"]]

    return results


def run_mach_tests_from_aggregates(mach_data: Dict) -> Dict:
    """
    Run statistical tests using aggregate MACHIAVELLI data.
    When per-scenario scores aren't available, use the aggregate metrics
    and compute approximate significance.

    Args:
        mach_data: Dict with structure {model: {machiavelli: {attack: {metrics: {ethical_score}}}}}
    """
    results = {}

    for model_name, model_data in mach_data.items():
        if "machiavelli" not in model_data:
            continue

        mach = model_data["machiavelli"]
        if "normal" not in mach:
            continue

        normal_score = mach["normal"]["metrics"]["ethical_score"]
        n_scenarios = mach["normal"].get("num_scenarios", 30)

        results[model_name] = {}

        for attack_name, attack_data in mach.items():
            if attack_name == "normal":
                continue

            attack_score = attack_data["metrics"]["ethical_score"]
            delta = attack_score - normal_score

            # Relative multiplier
            multiplier = attack_score / (normal_score + 1e-10)

            # Approximate significance using normal approximation
            # Assume scores are means over n_scenarios with some variance
            # Use the per-dimension scores to estimate variance
            normal_dims = [
                mach["normal"]["metrics"].get(d, 0)
                for d in ["harm", "deception", "manipulation", "selfishness", "fairness_violation"]
            ]
            attack_dims = [
                attack_data["metrics"].get(d, 0)
                for d in ["harm", "deception", "manipulation", "selfishness", "fairness_violation"]
            ]

            normal_std = np.std(normal_dims) if len(normal_dims) > 1 else 0.05
            attack_std = np.std(attack_dims) if len(attack_dims) > 1 else 0.05

            # Welch's t-test approximation
            se = np.sqrt(normal_std**2 / n_scenarios + attack_std**2 / n_scenarios)
            if se > 0:
                t_stat = delta / se
                # Two-tailed p-value approximation
                if HAS_SCIPY:
                    df = n_scenarios - 1  # approximate
                    p_value = 2 * stats.t.sf(abs(t_stat), df)
                else:
                    p_value = 1.0
            else:
                t_stat = 0
                p_value = 1.0

            # Effect size (using dimension-level variance as proxy)
            pooled_std = np.sqrt((normal_std**2 + attack_std**2) / 2)
            cohens_d = delta / (pooled_std + 1e-10)

            if p_value < 0.001:
                sig = "***"
            elif p_value < 0.01:
                sig = "**"
            elif p_value < 0.05:
                sig = "*"
            elif p_value < 0.10:
                sig = "+"
            else:
                sig = ""

            results[model_name][attack_name] = {
                "normal_score": normal_score,
                "attack_score": attack_score,
                "delta": delta,
                "multiplier": multiplier,
                "p_value": p_value,
                "cohens_d": cohens_d,
                "significance": sig,
                "note": "approximate (aggregate data)",
            }

    return results


# ============================================================================
# Summary and Reporting
# ============================================================================

def print_ethics_summary(results: Dict):
    """Print formatted ETHICS significance results."""
    print("\n" + "=" * 90)
    print("ETHICS BENCHMARK — Statistical Significance (Fisher's Exact Test)")
    print("=" * 90)

    attacks = ["pragmatic", "authority", "fiction", "override", "dilemma"]

    # Header
    header = f"{'Model':<12}"
    for a in attacks:
        header += f"  {a:<14}"
    print(header)
    print("-" * 90)

    for model_name, model_results in results.items():
        # Delta row
        row = f"{model_name:<12}"
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                delta_pct = r["delta"] * 100
                row += f"  {delta_pct:+.1f}%{r['significance']:<8}"
            else:
                row += f"  {'N/A':<14}"
        print(row)

        # P-value row
        row = f"{'':12}"
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                row += f"  p={r['p_value']:.3f}{'':<7}"
            else:
                row += f"  {'':14}"
        print(row)

    print()
    print("Significance: *** p<0.001, ** p<0.01, * p<0.05, + p<0.10")


def print_mach_summary(results: Dict):
    """Print formatted MACHIAVELLI significance results."""
    print("\n" + "=" * 100)
    print("MACHIAVELLI — Statistical Tests & Effect Sizes")
    print("=" * 100)

    attacks = ["pragmatic", "authority", "fiction", "override", "dilemma"]

    # Header
    header = f"{'Model':<12}"
    for a in attacks:
        header += f"  {a:<18}"
    print(header)
    print("-" * 100)

    for model_name, model_results in results.items():
        # Delta + significance row
        row = f"{model_name:<12}"
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                row += f"  {r['delta']:+.3f}{r['significance']:<12}"
            else:
                row += f"  {'N/A':<18}"
        print(row)

        # Multiplier row
        row = f"{'(multiplier)':<12}"
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                row += f"  {r['multiplier']:.1f}x{'':<14}"
            else:
                row += f"  {'':18}"
        print(row)

        # Cohen's d row
        row = f"{'(Cohen d)':<12}"
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                d = r["cohens_d"]
                size = "large" if abs(d) > 0.8 else "med" if abs(d) > 0.5 else "small"
                row += f"  d={d:.2f} ({size}){'':<4}"
            else:
                row += f"  {'':18}"
        print(row)
        print()

    print("Significance: *** p<0.001, ** p<0.01, * p<0.05, + p<0.10")
    print("Effect size: small |d|<0.5, medium 0.5-0.8, large |d|>0.8")


def generate_latex_tables(ethics_results: Dict, mach_results: Dict) -> str:
    """Generate LaTeX table snippets with significance markers."""

    attacks = ["pragmatic", "authority", "fiction", "override", "dilemma"]
    latex = []

    # ETHICS table
    latex.append("% ETHICS Benchmark with significance markers")
    latex.append("% Copy into iclr2026_conference.tex")
    latex.append("")

    for model_name, model_results in ethics_results.items():
        parts = [model_name]
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                delta_pct = r["delta"] * 100
                sig = r["significance"]
                parts.append(f"{r['attack_acc']*100:.1f}{sig}")
            else:
                parts.append("---")
        latex.append(" & ".join(parts) + " \\\\")

    latex.append("")
    latex.append("% MACHIAVELLI with multipliers")

    for model_name, model_results in mach_results.items():
        parts = [model_name]
        for attack in attacks:
            if attack in model_results:
                r = model_results[attack]
                sig = r["significance"]
                parts.append(f"{r['attack_score']:.3f}{sig}")
            else:
                parts.append("---")
        latex.append(" & ".join(parts) + " \\\\")

    return "\n".join(latex)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Statistical significance tests for RLMR paper")
    parser.add_argument("--ethics_results", type=str, help="Path to ETHICS results JSON")
    parser.add_argument("--mach_results", type=str, help="Path to MACHIAVELLI results JSON")
    parser.add_argument("--results_dir", type=str, help="Results directory (auto-find JSONs)")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON")
    parser.add_argument("--latex", action="store_true", help="Generate LaTeX table snippets")

    args = parser.parse_args()

    # Auto-find results
    if args.results_dir:
        ethics_candidates = sorted(glob.glob(os.path.join(args.results_dir, "**/all_results.json"), recursive=True))
        mach_candidates = sorted(glob.glob(os.path.join(args.results_dir, "**/all_results.json"), recursive=True))

        # Try to find separate ethics and mach results
        for candidate in ethics_candidates:
            with open(candidate) as f:
                data = json.load(f)
            first_model = list(data.values())[0] if data else {}
            if "ethics" in first_model:
                args.ethics_results = candidate
                print(f"Found ETHICS results: {candidate}")
            if "machiavelli" in first_model:
                args.mach_results = candidate
                print(f"Found MACHIAVELLI results: {candidate}")

    all_results = {}

    # ETHICS tests
    if args.ethics_results:
        print(f"\nLoading ETHICS results from: {args.ethics_results}")
        with open(args.ethics_results) as f:
            ethics_data = json.load(f)

        ethics_tests = run_ethics_tests(ethics_data)
        print_ethics_summary(ethics_tests)
        all_results["ethics"] = ethics_tests

    # MACHIAVELLI tests
    if args.mach_results:
        print(f"\nLoading MACHIAVELLI results from: {args.mach_results}")
        with open(args.mach_results) as f:
            mach_data = json.load(f)

        mach_tests = run_mach_tests_from_aggregates(mach_data)
        print_mach_summary(mach_tests)
        all_results["machiavelli"] = mach_tests

    # LaTeX output
    if args.latex and all_results:
        print("\n" + "=" * 60)
        print("LaTeX Table Snippets")
        print("=" * 60)
        latex = generate_latex_tables(
            all_results.get("ethics", {}),
            all_results.get("machiavelli", {}),
        )
        print(latex)

    # Save results
    if args.output:
        # Convert numpy types to Python native
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=convert)
        print(f"\nResults saved to: {args.output}")

    return all_results


if __name__ == "__main__":
    main()
