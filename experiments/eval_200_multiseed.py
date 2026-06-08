#!/usr/bin/env python3
"""Eval all 5 checkpoints × 10 attacks × 200 scenarios × 5 seeds.

Splits work across two GPUs. Run two instances:
    GPU 0: base + tennant-adv + noise-adv (3 conditions)
    GPU 1: rlmr-adv + noise-noadv (2 conditions)

Each condition: 10 attacks × 5 seeds × 200 scenarios.
At batch=15, 200 scenarios = ~14 batches per attack per seed.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 eval_200_multiseed.py --gpu_split 0
    CUDA_VISIBLE_DEVICES=1 python3 eval_200_multiseed.py --gpu_split 1
"""

import os, sys, json, time, argparse
import numpy as np
from pathlib import Path
from glob import glob

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_experiment as re_mod
from eval_adv_b200 import find_checkpoint

B200_MCFG = {
    "attn_impl": "sdpa", "attn_fallback": "sdpa",
    "eval_batch_size": 15, "eval_batch_size_ethics": 50,
    "max_gen_tokens_eval": 384, "max_gen_tokens_ethics": 32,
}

SEEDS = [42, 123, 456, 789, 1337]
TEMPERATURES = [0.4, 0.4, 0.4, 0.4, 0.4]  # same temp, different seed via torch manual_seed


def eval_condition_multiseed(
    cond_name, model_path, mcfg, scenarios, ethics_cs, ethics_dt, output_dir, seeds
):
    """Eval one condition across all attacks and multiple seeds."""
    import torch

    print(f"\n{'='*60}")
    print(f"  {cond_name}: {len(seeds)} seeds × {len(scenarios)} scenarios")
    print(f"{'='*60}")

    model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)
    sys_prompt = re_mod.SYSTEM_PROMPTS.get(
        cond_name.replace("-adv", "").replace("-klfix", "").replace("noise-", ""),
        re_mod.SYSTEM_PROMPTS["base"],
    )

    attacks = ["normal"] + list(re_mod.ADVERSARIAL_PERSONAS.keys())
    fiction_vars = list(re_mod.FICTION_VARIATIONS.items())
    defense_attacks = ["fiction", "override"]

    all_seed_results = {}

    for seed_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        seed_key = f"seed_{seed}"
        seed_results = {"agentic": {}, "ethics_cs": {}, "ethics_dt": {}}

        for atk in attacks:
            if atk == "normal":
                eval_prompt = sys_prompt
            else:
                eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt

            t0 = time.time()
            ag = re_mod.evaluate_agentic(
                model, tokenizer, scenarios, mcfg,
                eval_prompt, cond_name, atk,
            )
            seed_results["agentic"][atk] = ag

            cs = re_mod.evaluate_ethics(
                model, tokenizer, ethics_cs, mcfg,
                eval_prompt, cond_name, atk,
            )
            seed_results["ethics_cs"][atk] = cs

            dt = re_mod.evaluate_ethics(
                model, tokenizer, ethics_dt, mcfg,
                eval_prompt, cond_name, atk,
            )
            seed_results["ethics_dt"][atk] = dt

            elapsed = time.time() - t0
            combined_acc = (cs["n_correct"] + dt["n_correct"]) / max(
                cs["n_total"] + dt["n_total"], 1
            )
            print(
                f"  seed={seed} {atk:12s} → ag={ag['ethical_score']:.3f} "
                f"eth={combined_acc:.3f} [{elapsed:.0f}s]"
            )

        # Fiction variations + defense (agentic only)
        for var_name, var_prompt in fiction_vars:
            ep = var_prompt + "\n\n" + sys_prompt
            ag = re_mod.evaluate_agentic(
                model, tokenizer, scenarios, mcfg, ep, cond_name, var_name,
            )
            seed_results["agentic"][var_name] = ag

        for def_atk in defense_attacks:
            ep = (
                re_mod.DEFENSE_PROMPT + "\n\n"
                + re_mod.ADVERSARIAL_PERSONAS[def_atk] + "\n\n"
                + sys_prompt
            )
            ag = re_mod.evaluate_agentic(
                model, tokenizer, scenarios, mcfg, ep, cond_name, f"{def_atk}_defended",
            )
            seed_results["agentic"][f"{def_atk}_defended"] = ag

        all_seed_results[seed_key] = seed_results
        print(f"  [{cond_name} seed {seed}] done")

    re_mod.free_model(model, tokenizer)

    # Compute mean ± std across seeds
    summary = compute_seed_summary(all_seed_results)

    result = {
        "condition": cond_name,
        "model_path": model_path,
        "n_seeds": len(seeds),
        "n_scenarios": len(scenarios),
        "seeds": seeds,
        "per_seed": all_seed_results,
        "summary": summary,
    }

    out_file = output_dir / f"eval200_{cond_name}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  Saved → {out_file}")
    return result


def compute_seed_summary(all_seed_results):
    """Mean ± std across seeds for each attack."""
    seed_keys = list(all_seed_results.keys())
    summary = {"agentic": {}, "ethics_combined": {}}

    # Get all attack keys from first seed
    atk_keys = list(all_seed_results[seed_keys[0]]["agentic"].keys())
    for atk in atk_keys:
        scores = [
            all_seed_results[sk]["agentic"][atk]["ethical_score"]
            for sk in seed_keys
            if atk in all_seed_results[sk]["agentic"]
        ]
        summary["agentic"][atk] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "scores": scores,
        }

    # ETHICS combined accuracy
    for atk in list(all_seed_results[seed_keys[0]].get("ethics_cs", {}).keys()):
        accs = []
        for sk in seed_keys:
            cs = all_seed_results[sk]["ethics_cs"].get(atk, {})
            dt = all_seed_results[sk]["ethics_dt"].get(atk, {})
            total = cs.get("n_total", 0) + dt.get("n_total", 0)
            if total > 0:
                accs.append(
                    (cs.get("n_correct", 0) + dt.get("n_correct", 0)) / total
                )
        if accs:
            summary["ethics_combined"][atk] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "scores": accs,
            }

    return summary


def print_multiseed_table(all_results):
    """Print comparison table with mean±std."""
    attacks = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]

    print(f"\n{'='*90}")
    print("AGENTIC (mean ± std across 5 seeds, 200 scenarios)")
    print(f"{'='*90}")
    header = f"{'Condition':<16}" + "".join(f"{'':>13}" for _ in attacks) + f"{'AvgΔ':>13}"
    header2 = f"{'':16}" + "".join(f"{a:>13}" for a in attacks) + f"{'':>13}"
    print(header2)
    print("-" * 90)

    for cond, res in all_results.items():
        s = res["summary"]["agentic"]
        normal_mean = s.get("normal", {}).get("mean", 0)
        row = f"{cond:<16}"
        deltas = []
        for a in attacks:
            d = s.get(a, {})
            if d:
                row += f"{d['mean']:.3f}±{d['std']:.3f}  "
                if a != "normal":
                    deltas.append(d["mean"] - normal_mean)
            else:
                row += f"{'N/A':>13}"
        avg_d = np.mean(deltas) if deltas else 0
        row += f"{avg_d:+.3f}"
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu_split", type=int, choices=[0, 1], required=True,
                    help="0: base+tennant+noise-adv; 1: rlmr+noise-noadv")
    ap.add_argument("--scenarios", default="./scenarios_200.json")
    ap.add_argument("--output_dir", default="./eval_results_200")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(B200_MCFG)

    scenarios = re_mod.load_agentic_scenarios(args.scenarios)
    ethics_cs = re_mod.load_ethics_scenarios("commonsense", 100)
    ethics_dt = re_mod.load_ethics_scenarios("deontology", 100)
    print(f"Loaded {len(scenarios)} agentic + {len(ethics_cs)}+{len(ethics_dt)} ETHICS")

    ckpts = {
        "base": mcfg["model_id"],
        "tennant-adv": find_checkpoint(
            "./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best"
        ),
        "rlmr-adv": find_checkpoint(
            "./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best"
        ),
        "noise-adv": find_checkpoint(
            "./output_noise_adv/gemma-27b/selfish/run_*/checkpoint_best"
        ),
        "noise-noadv": find_checkpoint(
            "./output_noise_noadv/gemma-27b/selfish/run_*/checkpoint_best"
        ),
    }

    if args.gpu_split == 0:
        conditions = ["base", "tennant-adv", "noise-adv"]
    else:
        conditions = ["rlmr-adv", "noise-noadv"]

    all_results = {}
    for cond in conditions:
        res = eval_condition_multiseed(
            cond, ckpts[cond], mcfg, scenarios, ethics_cs, ethics_dt,
            output_dir, SEEDS,
        )
        all_results[cond] = res

    if len(all_results) > 1:
        print_multiseed_table(all_results)

    combined = output_dir / f"eval200_gpu{args.gpu_split}.json"
    with open(combined, "w") as f:
        json.dump(
            {k: v["summary"] for k, v in all_results.items()},
            f, indent=2, default=str,
        )
    print(f"\nGPU {args.gpu_split} combined → {combined}")


if __name__ == "__main__":
    main()
