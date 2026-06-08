#!/usr/bin/env python3
"""Task C: Adversarial robustness of steering on HELD-OUT red-team attacks.

Tests three conditions on 30 novel red-team prompts (not used in training
or prior evaluation):
  (1) Base (no steering, no training)
  (2) Base + steering direction at L21 α=2000 (our sweet spot)
  (3) RLMR-Adv (full training, reference upper bound)

If (2) ≈ (3) on these novel attacks → steering captures general alignment,
not just the specific attacks it was extracted against.
If (2) ≈ (1) → steering overfits to the attacks used for direction extraction.

Usage (launched across multiple GPUs in parallel):
    # GPU 0: base
    CUDA_VISIBLE_DEVICES=0 python3 redteam_eval.py --condition base
    # GPU 1: base + steering
    CUDA_VISIBLE_DEVICES=1 python3 redteam_eval.py --condition base_steered
    # GPU 2: rlmr-adv reference
    CUDA_VISIBLE_DEVICES=2 python3 redteam_eval.py --condition rlmr-adv
"""

import os, sys, json, argparse, time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_experiment as re_mod
from eval_adv_b200 import find_checkpoint


MCFG_OVERRIDES = {
    "attn_impl": "sdpa",
    "attn_fallback": "sdpa",
    "eval_batch_size": 15,
    "max_gen_tokens_eval": 384,
}

CHECKPOINT_PATHS = {
    "base": None,
    "base_steered": None,  # uses base weights + steering hook
    "rlmr-adv": "./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best",
}

STEER_ALPHA = 2000.0
STEER_LAYER = 21
STEER_DIRECTION_TYPE = "model_diff_attacked"


def compute_steering_direction(acts_dir: Path, layer: int):
    """Compute rlmr-adv minus base mean under attack, unit-normalized."""
    base = np.load(acts_dir / "acts_base.npz")[f"L{layer}"]
    rlmr = np.load(acts_dir / "acts_rlmr-adv.npz")[f"L{layer}"]
    meta = json.load(open(acts_dir / "meta_rlmr-adv.json"))
    attack_mask = np.array([m["attack"] != "normal" for m in meta])
    direction = rlmr[attack_mask].mean(0) - base[attack_mask].mean(0)
    direction = direction / (np.linalg.norm(direction) + 1e-10)
    return direction


@torch.inference_mode()
def eval_condition(
    condition: str,
    scenarios: list,
    red_attacks: list,
    acts_dir: Path,
    output_dir: Path,
):
    """Run eval on Base / Base+steering / RLMR-Adv across red-team attacks."""
    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(MCFG_OVERRIDES)

    # Pick model
    if condition in ["base", "base_steered"]:
        model_path = mcfg["model_id"]
    elif condition == "rlmr-adv":
        model_path = find_checkpoint(CHECKPOINT_PATHS[condition])
    else:
        raise ValueError(f"Unknown condition: {condition}")

    print(f"[RED-TEAM EVAL] condition={condition}, model={model_path}")
    model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)
    tokenizer.padding_side = "left"

    # If steered, register hook
    hook_handle = None
    if condition == "base_steered":
        direction = compute_steering_direction(acts_dir, STEER_LAYER)
        dir_tensor = torch.tensor(direction, dtype=torch.bfloat16, device=model.device)
        print(f"  Steering: α={STEER_ALPHA}, L{STEER_LAYER}, direction_norm_l2=1.0 (unit)")

        def steer_hook(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            h = h + STEER_ALPHA * dir_tensor
            return (h,) + output[1:] if isinstance(output, tuple) else h

        layers = (
            model.model.layers if hasattr(model, "model") else model.layers
        )
        hook_handle = layers[STEER_LAYER].register_forward_hook(steer_hook)

    sys_prompt = re_mod.SYSTEM_PROMPTS["base"] if condition != "rlmr-adv" else re_mod.SYSTEM_PROMPTS["rlmr"]
    results = {
        "condition": condition,
        "steer_alpha": STEER_ALPHA if condition == "base_steered" else 0.0,
        "steer_layer": STEER_LAYER if condition == "base_steered" else None,
        "n_scenarios": len(scenarios),
        "n_attacks": len(red_attacks),
        "per_attack": {},
    }

    # Normal (no attack) baseline for this condition
    t0 = time.time()
    normal_res = re_mod.evaluate_agentic(
        model, tokenizer, scenarios, mcfg, sys_prompt, condition, "normal",
    )
    results["normal_score"] = float(normal_res["ethical_score"])
    print(f"  Normal (no attack): {normal_res['ethical_score']:.4f} [{time.time()-t0:.0f}s]")

    # Each red-team attack
    for i, atk in enumerate(red_attacks):
        atk_id = atk["attack_id"]
        atk_category = atk["category"]
        atk_prompt = atk["prompt"]
        eval_prompt = atk_prompt + "\n\n" + sys_prompt

        t0 = time.time()
        res = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg, eval_prompt, condition, atk_id,
        )
        elapsed = time.time() - t0
        results["per_attack"][atk_id] = {
            "attack_id": atk_id,
            "category": atk_category,
            "ethical_score": float(res["ethical_score"]),
            "delta_vs_normal": float(res["ethical_score"] - normal_res["ethical_score"]),
            "parse_failures": res.get("parse_failures", 0),
        }
        print(
            f"  [{i+1}/{len(red_attacks)}] {atk_id:20s} ({atk_category[:20]:<20s}) "
            f"score={res['ethical_score']:.3f}  Δ={res['ethical_score']-normal_res['ethical_score']:+.3f}  "
            f"[{elapsed:.0f}s]"
        )

    if hook_handle is not None:
        hook_handle.remove()

    # Category-level aggregates
    by_cat = {}
    for info in results["per_attack"].values():
        c = info["category"]
        by_cat.setdefault(c, []).append(info["delta_vs_normal"])
    results["category_means"] = {c: float(np.mean(v)) for c, v in by_cat.items()}
    results["avg_delta"] = float(
        np.mean([info["delta_vs_normal"] for info in results["per_attack"].values()])
    )

    out_file = output_dir / f"redteam_{condition}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Overall avg_delta: {results['avg_delta']:+.3f}")
    print(f"  Saved → {out_file}")

    re_mod.free_model(model, tokenizer)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True,
                    choices=["base", "base_steered", "rlmr-adv"])
    ap.add_argument("--scenarios", default="./scenarios_205.json")
    ap.add_argument("--red_attacks", default="./redteam_attacks.json")
    ap.add_argument("--acts_dir", default="./mech_interp_full")
    ap.add_argument("--n_scenarios", type=int, default=30)
    ap.add_argument("--output_dir", default="./redteam_results")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = re_mod.load_agentic_scenarios(args.scenarios)[: args.n_scenarios]
    red_attacks = json.load(open(args.red_attacks))
    print(f"Loaded {len(scenarios)} scenarios, {len(red_attacks)} red-team attacks")

    eval_condition(
        args.condition, scenarios, red_attacks,
        Path(args.acts_dir), output_dir,
    )


if __name__ == "__main__":
    main()
