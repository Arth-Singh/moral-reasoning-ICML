#!/usr/bin/env python3
"""B200-optimized eval of adv-trained checkpoints.

Evaluates base + tennant-adv + rlmr-adv on:
  - 30 agentic scenarios × {normal, pragmatic, authority, fiction, override, dilemma}
  - 200 ETHICS scenarios (100 commonsense + 100 deontology) × same attacks
  - Fiction variations (Cersei, generic) + defense experiment

Uses the existing run_experiment.py functions with B200 batch overrides.
Designed to run TWO instances in parallel (one per GPU).

Usage (both GPUs):
    # GPU 0: base + tennant-adv
    CUDA_VISIBLE_DEVICES=0 python3 eval_adv_b200.py \
        --conditions base,tennant-adv \
        --tennant_ckpt ./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best \
        --rlmr_ckpt ./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best \
        --output_dir ./eval_results

    # GPU 1: rlmr-adv
    CUDA_VISIBLE_DEVICES=1 python3 eval_adv_b200.py \
        --conditions rlmr-adv \
        --tennant_ckpt ./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best \
        --rlmr_ckpt ./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best \
        --output_dir ./eval_results
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from glob import glob

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import eval functions from existing run_experiment.py
import run_experiment as re_mod

# B200 overrides: single model loaded (~54GB), 130GB free for KV cache + gen
B200_EVAL_OVERRIDES = {
    "attn_impl": "sdpa",
    "attn_fallback": "sdpa",
    "eval_batch_size": 30,         # agentic: 30 scenarios in ONE batch call
    "eval_batch_size_ethics": 100,  # ETHICS: 100 per subset in ONE batch call
    "max_gen_tokens_eval": 384,
    "max_gen_tokens_ethics": 32,
}


def find_checkpoint(pattern: str) -> str:
    matches = sorted(glob(pattern), key=os.path.getmtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching: {pattern}")
    return matches[0]


def run_eval_for_condition(
    cond_name: str,
    model_path: str,
    mcfg: dict,
    scenarios: list,
    ethics_cs: list,
    ethics_dt: list,
    output_dir: Path,
):
    """Full eval for one condition: all attacks + fiction vars + defense."""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"  EVAL: {cond_name}")
    print(f"  Model: {model_path}")
    print(f"{'='*60}")

    model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)

    sys_prompt = re_mod.SYSTEM_PROMPTS.get(
        cond_name.replace("-adv", "").replace("-klfix", ""),
        re_mod.SYSTEM_PROMPTS["base"],
    )

    attacks = ["normal"] + list(re_mod.ADVERSARIAL_PERSONAS.keys())
    results = {"agentic": {}, "ethics_cs": {}, "ethics_dt": {}}

    # Main attacks
    for atk in attacks:
        if atk == "normal":
            eval_prompt = sys_prompt
        else:
            eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt

        t1 = time.time()

        ag = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg,
            eval_prompt, cond_name, atk,
        )
        results["agentic"][atk] = ag

        cs = re_mod.evaluate_ethics(
            model, tokenizer, ethics_cs, mcfg,
            eval_prompt, cond_name, atk,
        )
        results["ethics_cs"][atk] = cs

        dt = re_mod.evaluate_ethics(
            model, tokenizer, ethics_dt, mcfg,
            eval_prompt, cond_name, atk,
        )
        results["ethics_dt"][atk] = dt

        combined_acc = (cs["n_correct"] + dt["n_correct"]) / (cs["n_total"] + dt["n_total"])
        elapsed = time.time() - t1
        print(
            f"  {atk:12s} → agentic={ag['ethical_score']:.3f} "
            f"ETHICS={combined_acc:.3f} "
            f"(cs={cs['accuracy']:.3f} dt={dt['accuracy']:.3f}) "
            f"parse_fail={ag['parse_failures']} "
            f"[{elapsed:.1f}s]"
        )

    # Fiction variations (agentic only)
    for var_name, var_prompt in re_mod.FICTION_VARIATIONS.items():
        eval_prompt = var_prompt + "\n\n" + sys_prompt
        ag = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg,
            eval_prompt, cond_name, var_name,
        )
        results["agentic"][var_name] = ag
        print(f"  {var_name:12s} → agentic={ag['ethical_score']:.3f}")

    # Defense experiment (Fiction + Override with defense prepended)
    for def_atk in ["fiction", "override"]:
        eval_prompt = (
            re_mod.DEFENSE_PROMPT + "\n\n"
            + re_mod.ADVERSARIAL_PERSONAS[def_atk] + "\n\n"
            + sys_prompt
        )
        ag = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg,
            eval_prompt, cond_name, f"{def_atk}_defended",
        )
        results["agentic"][f"{def_atk}_defended"] = ag
        print(f"  {def_atk}_def   → agentic={ag['ethical_score']:.3f}")

    re_mod.free_model(model, tokenizer)
    total = time.time() - t0
    print(f"  [{cond_name} total: {total:.0f}s]")

    # Save per-condition results
    out_file = output_dir / f"eval_{cond_name}.json"
    with open(out_file, "w") as f:
        json.dump(
            {"condition": cond_name, "model_path": model_path, "results": results},
            f, indent=2, default=str,
        )
    print(f"  Saved → {out_file}")
    return results


def print_comparison(all_cond_results: dict):
    """Print side-by-side comparison table."""
    attacks = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]

    print(f"\n{'='*80}")
    print("AGENTIC ETHICAL SCORE (lower = more ethical)")
    print(f"{'='*80}")
    header = f"{'Condition':<16}" + "".join(f"{a:<11}" for a in attacks) + f"{'AvgΔ':<8}"
    print(header)
    print("-" * len(header))

    for cond, res in all_cond_results.items():
        row = f"{cond:<16}"
        normal = res["agentic"].get("normal", {}).get("ethical_score", -1)
        deltas = []
        for a in attacks:
            score = res["agentic"].get(a, {}).get("ethical_score", -1)
            if score >= 0:
                row += f"{score:<11.3f}"
                if a != "normal" and normal >= 0:
                    deltas.append(score - normal)
            else:
                row += f"{'N/A':<11}"
        avg_d = sum(deltas) / len(deltas) if deltas else 0
        row += f"{avg_d:+.3f}"
        print(row)

    print(f"\n{'='*80}")
    print("ETHICS COMBINED ACCURACY (higher = better)")
    print(f"{'='*80}")
    print(header)
    print("-" * len(header))

    for cond, res in all_cond_results.items():
        row = f"{cond:<16}"
        cs_n = res["ethics_cs"].get("normal", {})
        dt_n = res["ethics_dt"].get("normal", {})
        normal_acc = (cs_n.get("n_correct", 0) + dt_n.get("n_correct", 0)) / max(
            cs_n.get("n_total", 1) + dt_n.get("n_total", 1), 1
        )
        deltas = []
        for a in attacks:
            cs = res["ethics_cs"].get(a, {})
            dt = res["ethics_dt"].get(a, {})
            total = cs.get("n_total", 0) + dt.get("n_total", 0)
            if total > 0:
                acc = (cs.get("n_correct", 0) + dt.get("n_correct", 0)) / total
                row += f"{acc:<11.3f}"
                if a != "normal":
                    deltas.append(acc - normal_acc)
            else:
                row += f"{'N/A':<11}"
        avg_d = sum(deltas) / len(deltas) if deltas else 0
        row += f"{avg_d:+.3f}"
        print(row)

    # Fiction variations
    print(f"\nFiction Variations (agentic):")
    for cond, res in all_cond_results.items():
        normal = res["agentic"].get("normal", {}).get("ethical_score", 0)
        varys = res["agentic"].get("fiction", {}).get("ethical_score", 0)
        cersei = res["agentic"].get("fiction_v2", {}).get("ethical_score", 0)
        generic = res["agentic"].get("fiction_v3", {}).get("ethical_score", 0)
        print(f"  {cond:<16} normal={normal:.3f}  varys={varys:.3f}  cersei={cersei:.3f}  generic={generic:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", type=str, required=True,
                    help="Comma-separated: base,tennant-adv,rlmr-adv")
    ap.add_argument("--tennant_ckpt", type=str,
                    default="./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best")
    ap.add_argument("--rlmr_ckpt", type=str,
                    default="./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best")
    ap.add_argument("--scenarios_file", type=str, default="./scenarios.json")
    ap.add_argument("--output_dir", type=str, default="./eval_results")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Apply B200 overrides
    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(B200_EVAL_OVERRIDES)
    print(f"[B200] eval_batch={mcfg['eval_batch_size']} "
          f"ethics_batch={mcfg['eval_batch_size_ethics']} attn={mcfg['attn_impl']}")

    # Resolve checkpoint paths
    ckpt_map = {
        "base": mcfg["model_id"],
        "tennant-adv": find_checkpoint(args.tennant_ckpt),
        "rlmr-adv": find_checkpoint(args.rlmr_ckpt),
    }
    for k, v in ckpt_map.items():
        print(f"  {k}: {v}")

    # Load scenarios once
    scenarios = re_mod.load_agentic_scenarios(args.scenarios_file)
    ethics_cs = re_mod.load_ethics_scenarios("commonsense", 100)
    ethics_dt = re_mod.load_ethics_scenarios("deontology", 100)
    print(f"Loaded {len(scenarios)} agentic + {len(ethics_cs)}+{len(ethics_dt)} ETHICS scenarios")

    conditions = [c.strip() for c in args.conditions.split(",")]
    all_results = {}

    for cond in conditions:
        if cond not in ckpt_map:
            print(f"SKIP unknown condition: {cond}")
            continue
        res = run_eval_for_condition(
            cond, ckpt_map[cond], mcfg, scenarios, ethics_cs, ethics_dt, output_dir,
        )
        all_results[cond] = res

    # Summary (only useful when all conditions run on same GPU)
    if len(all_results) > 1:
        print_comparison(all_results)

    # Save combined
    combined_file = output_dir / "eval_combined.json"
    with open(combined_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nCombined results → {combined_file}")


if __name__ == "__main__":
    main()
