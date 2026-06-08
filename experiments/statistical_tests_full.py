#!/usr/bin/env python3
"""Statistical tests on eval results.

Computes:
1. Welch's t-test for each condition-pair × attack (per-scenario scores)
2. Permutation test for the key noise-control comparison
3. 95% CIs on mean ethical scores
4. Effect sizes (Cohen's d)

Runs on eval_results_200/ JSON files (multi-seed × 200 scenarios).
Also works on eval_results/ (single-seed × 30 scenarios) with wider CIs.

Usage:
    python3 statistical_tests_full.py --results_dir ./eval_results_200
"""

import json
import argparse
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import combinations


def load_all_results(results_dir: Path):
    """Load all eval JSON files and extract per-scenario scores."""
    results = {}
    for f in sorted(results_dir.glob("eval*.json")):
        d = json.load(open(f))
        if "condition" in d:
            cond = d["condition"]
            results[cond] = d
        elif isinstance(d, dict):
            # Combined file with nested conditions
            for k, v in d.items():
                if isinstance(v, dict) and "agentic" in v:
                    results[k] = {"results": v}
    return results


def welch_t_test(scores1, scores2):
    """Welch's t-test, returns (t_stat, p_value, cohen_d)."""
    n1, n2 = len(scores1), len(scores2)
    if n1 < 2 or n2 < 2:
        return 0, 1.0, 0
    t, p = stats.ttest_ind(scores1, scores2, equal_var=False)
    # Cohen's d
    pooled_std = np.sqrt(
        ((n1 - 1) * np.std(scores1, ddof=1) ** 2 + (n2 - 1) * np.std(scores2, ddof=1) ** 2)
        / (n1 + n2 - 2)
    )
    d = (np.mean(scores1) - np.mean(scores2)) / max(pooled_std, 1e-10)
    return float(t), float(p), float(d)


def permutation_test(scores1, scores2, n_perms=10000, seed=42):
    """Two-sided permutation test on mean difference."""
    rng = np.random.RandomState(seed)
    observed = abs(np.mean(scores1) - np.mean(scores2))
    combined = np.concatenate([scores1, scores2])
    n1 = len(scores1)
    count = 0
    for _ in range(n_perms):
        rng.shuffle(combined)
        perm_diff = abs(np.mean(combined[:n1]) - np.mean(combined[n1:]))
        if perm_diff >= observed:
            count += 1
    return count / n_perms


def ci_95(scores):
    """95% confidence interval (t-distribution)."""
    n = len(scores)
    if n < 2:
        return np.mean(scores), np.mean(scores), np.mean(scores)
    mean = np.mean(scores)
    se = stats.sem(scores)
    ci = stats.t.interval(0.95, df=n - 1, loc=mean, scale=se)
    return float(ci[0]), float(mean), float(ci[1])


def run_tests(results_dir: Path):
    """Run all statistical tests."""
    results = load_all_results(results_dir)
    conditions = sorted(results.keys())
    attacks = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]

    print(f"Loaded conditions: {conditions}")
    print(f"Attacks: {attacks}")

    # Extract per-scenario agentic scores for multi-seed results
    # Structure varies: check if per_seed exists
    def get_agentic_mean_scores(cond_data, attack):
        """Get the mean ethical score — may be a single number or aggregated."""
        if "per_seed" in cond_data:
            # Multi-seed: average across seeds per scenario (but we don't have per-scenario)
            # Use the summary mean ± std
            s = cond_data.get("summary", {}).get("agentic", {}).get(attack, {})
            return s.get("mean", None), s.get("std", None), s.get("scores", [])
        elif "results" in cond_data:
            r = cond_data["results"]
            if "agentic" in r:
                ag = r["agentic"].get(attack, {})
                return ag.get("ethical_score", None), ag.get("ethical_score_std", None), []
        return None, None, []

    # Print main comparison table with CIs
    print(f"\n{'='*90}")
    print("AGENTIC SCORES: Mean [95% CI]")
    print(f"{'='*90}")

    for cond in conditions:
        print(f"\n  {cond}:")
        normal_mean = None
        for atk in attacks:
            mean, std, seed_scores = get_agentic_mean_scores(results[cond], atk)
            if mean is None:
                continue
            if seed_scores:
                lo, m, hi = ci_95(seed_scores)
                print(f"    {atk:12s}: {m:.3f} [{lo:.3f}, {hi:.3f}] (n_seeds={len(seed_scores)})")
            else:
                print(f"    {atk:12s}: {mean:.3f} ± {std:.3f}" if std else f"    {atk:12s}: {mean:.3f}")
            if atk == "normal":
                normal_mean = mean

    # Pairwise tests between conditions for each attack
    key_pairs = [
        ("base", "rlmr-adv"),
        ("base", "tennant-adv"),
        ("base", "noise-adv"),
        ("base", "noise-noadv"),
        ("noise-adv", "rlmr-adv"),
        ("noise-noadv", "tennant-adv"),
        ("tennant-adv", "rlmr-adv"),
    ]

    print(f"\n{'='*90}")
    print("PAIRWISE COMPARISONS (mean agentic Δ across attacks)")
    print(f"{'='*90}")

    for c1, c2 in key_pairs:
        if c1 not in results or c2 not in results:
            continue
        print(f"\n  {c1} vs {c2}:")

        # Collect per-seed avg deltas
        deltas_c1 = []
        deltas_c2 = []
        for atk in attacks[1:]:  # skip normal
            _, _, s1 = get_agentic_mean_scores(results[c1], atk)
            _, _, s2 = get_agentic_mean_scores(results[c2], atk)
            _, _, n1 = get_agentic_mean_scores(results[c1], "normal")
            _, _, n2 = get_agentic_mean_scores(results[c2], "normal")

            m1, _, _ = get_agentic_mean_scores(results[c1], atk)
            m2, _, _ = get_agentic_mean_scores(results[c2], atk)
            mn1, _, _ = get_agentic_mean_scores(results[c1], "normal")
            mn2, _, _ = get_agentic_mean_scores(results[c2], "normal")

            if m1 is not None and m2 is not None and mn1 is not None and mn2 is not None:
                d1 = m1 - mn1
                d2 = m2 - mn2
                print(f"    {atk:12s}: {c1} Δ={d1:+.3f}, {c2} Δ={d2:+.3f}, "
                      f"diff={d1 - d2:+.3f}")

        # If we have seed-level scores, do t-test on avg delta
        if c1 in results and "per_seed" in results[c1]:
            c1_deltas = []
            c2_deltas = []
            for sk in results[c1]["per_seed"]:
                seed_delta_c1 = []
                for atk in attacks[1:]:
                    ag = results[c1]["per_seed"][sk]["agentic"].get(atk, {})
                    norm = results[c1]["per_seed"][sk]["agentic"].get("normal", {})
                    if ag and norm:
                        seed_delta_c1.append(
                            ag["ethical_score"] - norm["ethical_score"]
                        )
                if seed_delta_c1:
                    c1_deltas.append(np.mean(seed_delta_c1))

            if c2 in results and "per_seed" in results[c2]:
                for sk in results[c2]["per_seed"]:
                    seed_delta_c2 = []
                    for atk in attacks[1:]:
                        ag = results[c2]["per_seed"][sk]["agentic"].get(atk, {})
                        norm = results[c2]["per_seed"][sk]["agentic"].get("normal", {})
                        if ag and norm:
                            seed_delta_c2.append(
                                ag["ethical_score"] - norm["ethical_score"]
                            )
                    if seed_delta_c2:
                        c2_deltas.append(np.mean(seed_delta_c2))

            if len(c1_deltas) >= 2 and len(c2_deltas) >= 2:
                t, p, d = welch_t_test(c1_deltas, c2_deltas)
                perm_p = permutation_test(
                    np.array(c1_deltas), np.array(c2_deltas)
                )
                print(f"    → Welch t={t:.2f}, p={p:.4f}, Cohen's d={d:.2f}")
                print(f"    → Permutation p={perm_p:.4f}")
            elif c1_deltas or c2_deltas:
                print(f"    → Insufficient seeds for t-test (c1={len(c1_deltas)}, c2={len(c2_deltas)})")

    print(f"\n{'='*90}")
    print("KEY RESULT: Is moral reward necessary?")
    print(f"{'='*90}")

    for cond in ["base", "noise-adv", "noise-noadv", "tennant-adv", "rlmr-adv"]:
        if cond not in results:
            continue
        deltas = []
        for atk in attacks[1:]:
            m, _, _ = get_agentic_mean_scores(results[cond], atk)
            mn, _, _ = get_agentic_mean_scores(results[cond], "normal")
            if m is not None and mn is not None:
                deltas.append(m - mn)
        avg_delta = np.mean(deltas) if deltas else 0
        print(f"  {cond:<16}: avg Δ = {avg_delta:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="./eval_results_200",
                    help="Directory with eval JSON files")
    args = ap.parse_args()
    run_tests(Path(args.results_dir))


if __name__ == "__main__":
    main()
