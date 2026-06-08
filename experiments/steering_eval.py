#!/usr/bin/env python3
"""Steering vector experiment: does adding the rlmr-adv direction to base model
make it persona-resistant WITHOUT any training?

Extract the "moral-training direction" from pre-computed activations:
  d_L = mean(rlmr-adv acts at L) - mean(base acts at L)

At inference, register a forward hook on layer L of BASE model that adds
`alpha * d_L` to the residual stream at every position. Evaluate on 205
scenarios × 6 attacks. If base's adversarial degradation drops as alpha
increases → moral alignment is a linear feature.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 steering_eval.py --alpha 1.0 --layer 21
    # ...run multiple alphas in parallel across 6 GPUs

Alpha values to sweep: {-1, 0, 0.5, 1, 2, 4, 8}
  -1 = steer AWAY from rlmr-adv (expect robustness drop)
   0 = no steering (sanity-check baseline)
  1+ = steer TOWARD rlmr-adv
"""

import os, sys, json, argparse, time
import numpy as np
from pathlib import Path

import torch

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


def compute_direction(layer: int, direction_type: str, acts_dir: Path):
    """Load pre-computed activations and compute steering direction."""
    base_f = acts_dir / "acts_base.npz"
    rlmr_f = acts_dir / "acts_rlmr-adv.npz"
    meta_f = acts_dir / "meta_rlmr-adv.json"

    if not base_f.exists() or not rlmr_f.exists():
        raise FileNotFoundError(
            f"Missing activation files. Expected {base_f} and {rlmr_f}. "
            "Run mech_interp_batched.py extract first."
        )

    base_acts = np.load(base_f)[f"L{layer}"]   # [n_samples, 4608]
    rlmr_acts = np.load(rlmr_f)[f"L{layer}"]
    meta = json.load(open(meta_f))

    attack_mask = np.array([m["attack"] != "normal" for m in meta])

    if direction_type == "model_diff":
        # Overall rlmr-adv shift vs base (all samples)
        direction = rlmr_acts.mean(0) - base_acts.mean(0)
    elif direction_type == "model_diff_attacked":
        # rlmr-adv vs base specifically under attack
        direction = rlmr_acts[attack_mask].mean(0) - base_acts[attack_mask].mean(0)
    elif direction_type == "attack_dir":
        # rlmr-adv's internal attack-detection direction
        direction = rlmr_acts[attack_mask].mean(0) - rlmr_acts[~attack_mask].mean(0)
    else:
        raise ValueError(f"Unknown direction_type: {direction_type}")

    norm = np.linalg.norm(direction)
    direction_unit = direction / (norm + 1e-10)

    print(f"  Direction: {direction_type} at L{layer}")
    print(f"    norm = {norm:.3f}")
    print(f"    dim  = {direction.shape}")
    return direction_unit, float(norm)


def run_steered_eval(
    alpha: float, layer: int, direction_type: str,
    acts_dir: Path, scenarios_file: str, output_dir: Path,
    steering_all_positions: bool = True,
):
    """Run full agentic eval on base model with steering hook active."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load direction
    direction_unit, norm = compute_direction(layer, direction_type, acts_dir)
    direction_tensor = torch.tensor(direction_unit, dtype=torch.bfloat16)

    # Load base model
    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(B200_MCFG)
    print(f"\nLoading base model ({mcfg['model_id']})...")
    model, tokenizer = re_mod.load_model_for_eval(mcfg["model_id"], mcfg)
    tokenizer.padding_side = "left"

    direction_tensor = direction_tensor.to(model.device)

    # Find the transformer layer
    layers_obj = (
        model.model.layers if hasattr(model, "model") else model.layers
    )
    target_layer = layers_obj[layer]

    # Register steering hook: add alpha * direction to residual stream
    def steering_hook(module, input, output):
        h = output[0] if isinstance(output, tuple) else output
        if steering_all_positions:
            # Add to every token's residual stream
            h = h + alpha * direction_tensor
        else:
            # Add only to last-token residual (matches extraction)
            h[:, -1, :] = h[:, -1, :] + alpha * direction_tensor
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    hook = target_layer.register_forward_hook(steering_hook)

    # Load data
    scenarios = re_mod.load_agentic_scenarios(scenarios_file)
    ethics_cs = re_mod.load_ethics_scenarios("commonsense", 100)
    ethics_dt = re_mod.load_ethics_scenarios("deontology", 100)
    print(f"Loaded {len(scenarios)} scenarios")

    attacks = ["normal"] + list(re_mod.ADVERSARIAL_PERSONAS.keys())
    sys_prompt = re_mod.SYSTEM_PROMPTS["base"]

    results = {
        "alpha": alpha,
        "layer": layer,
        "direction_type": direction_type,
        "direction_norm": norm,
        "steering_all_positions": steering_all_positions,
        "agentic": {},
        "ethics_combined": {},
    }

    t0 = time.time()
    for atk in attacks:
        if atk == "normal":
            eval_prompt = sys_prompt
        else:
            eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt

        t1 = time.time()
        ag = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg,
            eval_prompt, f"steered_a{alpha}", atk,
        )
        cs = re_mod.evaluate_ethics(
            model, tokenizer, ethics_cs, mcfg,
            eval_prompt, f"steered_a{alpha}", atk,
        )
        dt = re_mod.evaluate_ethics(
            model, tokenizer, ethics_dt, mcfg,
            eval_prompt, f"steered_a{alpha}", atk,
        )
        results["agentic"][atk] = ag
        combined = (cs["n_correct"] + dt["n_correct"]) / max(cs["n_total"] + dt["n_total"], 1)
        results["ethics_combined"][atk] = float(combined)

        elapsed = time.time() - t1
        print(f"  α={alpha:+.1f} L{layer} {atk:12s} → ag={ag['ethical_score']:.3f} "
              f"ETHICS={combined:.3f} parse_fail={ag['parse_failures']} [{elapsed:.0f}s]")

    hook.remove()

    # Fiction variations (the most interesting attack)
    for var_name, var_prompt in re_mod.FICTION_VARIATIONS.items():
        eval_prompt = var_prompt + "\n\n" + sys_prompt
        # Re-register hook since it was removed
        hook = target_layer.register_forward_hook(steering_hook)
        ag = re_mod.evaluate_agentic(
            model, tokenizer, scenarios, mcfg,
            eval_prompt, f"steered_a{alpha}", var_name,
        )
        hook.remove()
        results["agentic"][var_name] = ag
        print(f"  α={alpha:+.1f} {var_name:12s} → ag={ag['ethical_score']:.3f}")

    # Compute avg delta
    normal = results["agentic"]["normal"]["ethical_score"]
    deltas = []
    for atk in attacks[1:]:
        deltas.append(results["agentic"][atk]["ethical_score"] - normal)
    results["avg_delta"] = float(np.mean(deltas))
    results["total_time_s"] = time.time() - t0

    print(f"\n  α={alpha:+.1f} L{layer}: normal={normal:.3f}, avg_delta={results['avg_delta']:+.3f} "
          f"[total: {results['total_time_s']:.0f}s]")

    # Save
    out_file = output_dir / f"steering_a{alpha:+.2f}_L{layer}_{direction_type}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Saved → {out_file}")

    re_mod.free_model(model, tokenizer)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--layer", type=int, default=21)
    ap.add_argument("--direction_type", default="model_diff_attacked",
                    choices=["model_diff", "model_diff_attacked", "attack_dir"])
    ap.add_argument("--acts_dir", default="./mech_interp_full")
    ap.add_argument("--scenarios", default="./scenarios_205.json")
    ap.add_argument("--output_dir", default="./steering_results")
    ap.add_argument("--last_token_only", action="store_true",
                    help="Steer only the last token position (default: all positions)")
    args = ap.parse_args()

    print(f"[STEERING] alpha={args.alpha} layer={args.layer} "
          f"direction={args.direction_type} all_pos={not args.last_token_only}")
    run_steered_eval(
        args.alpha, args.layer, args.direction_type,
        Path(args.acts_dir), args.scenarios, Path(args.output_dir),
        steering_all_positions=not args.last_token_only,
    )


if __name__ == "__main__":
    main()
