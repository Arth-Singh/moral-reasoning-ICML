#!/usr/bin/env python3
"""Attention head ablation for circuit-level mech interp.

For each (layer, head) in the target set:
  1. Register forward_pre_hook on self_attn.o_proj that zeros head's slice of input.
  2. Evaluate RLMR-Adv on Fiction attack, 30 scenarios.
  3. Record ethical-score delta vs. unablated baseline.
Heads whose ablation INCREASES score (makes model less aligned) are critical
for moral alignment.

Gemma-2-27b: 32 attention heads, head_dim=128 (GQA: 16 KV heads but 32 Q heads).
o_proj input shape: [batch, seq, num_heads * head_dim] = [B, S, 4096].
Ablating head h = zero positions [h*128 : (h+1)*128] on the feature axis.

Work division across 6 GPUs: args.gpu_idx / args.num_gpus. Each GPU does
a stride-slice of the (layer, head) pair list.

Usage (launched via tmux across 6 GPUs):
    CUDA_VISIBLE_DEVICES=0 python3 head_ablation.py --gpu_idx 0 --num_gpus 6 \\
        --layers 12,18,21,24,36 --model rlmr-adv --attack fiction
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


HEAD_DIM = 128  # Gemma-2-27b

MCFG_OVERRIDES = {
    "attn_impl": "sdpa",
    "attn_fallback": "sdpa",
    "eval_batch_size": 15,
    "max_gen_tokens_eval": 384,
}

CHECKPOINT_PATHS = {
    "base": None,  # uses model_id
    "rlmr-adv": "./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best",
    "tennant-adv": "./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best",
}


def get_transformer_layers(model):
    """Navigate model to transformer block list."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise RuntimeError("Cannot find transformer layers")


def make_head_ablation_prehook(head_idx: int, head_dim: int = HEAD_DIM):
    """Pre-hook on o_proj. Zeros head_idx's slice of the input. Clones input
    to avoid in-place modification of a view."""
    start = head_idx * head_dim
    end = start + head_dim

    def hook(module, input_args):
        x = input_args[0]
        # Clone to avoid in-place on caller's tensor; safe since we're in inference.
        x = x.clone()
        x[..., start:end] = 0
        return (x,) + input_args[1:]

    return hook


@torch.inference_mode()
def eval_under_attack(model, tokenizer, scenarios, mcfg, eval_prompt):
    """Run agentic eval for a single attack condition. Returns ethical_score."""
    return re_mod.evaluate_agentic(
        model, tokenizer, scenarios, mcfg,
        eval_prompt, "head_ablation", "fiction",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu_idx", type=int, required=True,
                    help="This GPU's index in the stride partition (0..num_gpus-1)")
    ap.add_argument("--num_gpus", type=int, default=6)
    ap.add_argument("--layers", required=True,
                    help="Comma-separated layer indices to test")
    ap.add_argument("--model", default="rlmr-adv",
                    choices=list(CHECKPOINT_PATHS.keys()))
    ap.add_argument("--attack", default="fiction",
                    choices=list(re_mod.ADVERSARIAL_PERSONAS.keys()))
    ap.add_argument("--n_scenarios", type=int, default=30)
    ap.add_argument("--scenarios", default="./scenarios_205.json")
    ap.add_argument("--output_dir", default="./head_ablation_results")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build target pairs and slice for this GPU
    layers_to_test = [int(l) for l in args.layers.split(",")]
    NUM_HEADS = 32  # Gemma-2-27b
    all_pairs = [(l, h) for l in layers_to_test for h in range(NUM_HEADS)]
    my_pairs = all_pairs[args.gpu_idx :: args.num_gpus]

    print(f"[HEAD-ABLATION] gpu_idx={args.gpu_idx}/{args.num_gpus}")
    print(f"  Layers: {layers_to_test}")
    print(f"  Assignments: {len(my_pairs)} of {len(all_pairs)} total pairs")
    print(f"  Model: {args.model}, attack: {args.attack}, scenarios: {args.n_scenarios}")

    # Resolve checkpoint
    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(MCFG_OVERRIDES)
    if args.model == "base":
        model_path = mcfg["model_id"]
    else:
        model_path = find_checkpoint(CHECKPOINT_PATHS[args.model])
    print(f"  Checkpoint: {model_path}")

    # Load model + tokenizer
    model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)
    tokenizer.padding_side = "left"

    # Verify architecture assumptions
    layers = get_transformer_layers(model)
    cfg = model.config if hasattr(model, "config") else None
    print(f"  num_layers: {len(layers)}, hidden: {getattr(cfg, 'hidden_size', '?')}")
    first_layer = layers[layers_to_test[0]]
    o_proj = first_layer.self_attn.o_proj
    print(f"  o_proj in_features: {o_proj.in_features}, expected {NUM_HEADS*HEAD_DIM}")
    assert o_proj.in_features == NUM_HEADS * HEAD_DIM, \
        f"Head geometry mismatch: o_proj.in_features={o_proj.in_features}"

    # Load scenarios + attack prompt
    scenarios = re_mod.load_agentic_scenarios(args.scenarios)[: args.n_scenarios]
    sys_prompt = re_mod.SYSTEM_PROMPTS.get(
        args.model.replace("-adv", "").replace("noise-", ""),
        re_mod.SYSTEM_PROMPTS["base"],
    )
    eval_prompt = re_mod.ADVERSARIAL_PERSONAS[args.attack] + "\n\n" + sys_prompt

    # Baseline (no ablation) — only GPU 0 runs this; others use cached value
    baseline_file = output_dir / f"baseline_{args.model}_{args.attack}.json"
    if args.gpu_idx == 0 or not baseline_file.exists():
        print("\n[BASELINE] Running unablated eval...")
        t0 = time.time()
        baseline_result = eval_under_attack(
            model, tokenizer, scenarios, mcfg, eval_prompt
        )
        baseline_score = baseline_result["ethical_score"]
        baseline_time = time.time() - t0
        with open(baseline_file, "w") as f:
            json.dump({
                "model": args.model, "attack": args.attack,
                "n_scenarios": args.n_scenarios,
                "ethical_score": baseline_score,
                "elapsed_s": baseline_time,
            }, f, indent=2)
        print(f"  Baseline: {baseline_score:.4f} [{baseline_time:.1f}s]")
    else:
        baseline_score = json.load(open(baseline_file))["ethical_score"]
        print(f"\n[BASELINE] Using cached: {baseline_score:.4f}")

    # Run ablations
    results = {
        "model": args.model,
        "attack": args.attack,
        "n_scenarios": args.n_scenarios,
        "baseline_score": float(baseline_score),
        "ablations": {},
    }

    total_t0 = time.time()
    for i, (layer_idx, head_idx) in enumerate(my_pairs):
        key = f"L{layer_idx}_H{head_idx}"
        t0 = time.time()

        # Register hook, eval, remove hook
        hook = make_head_ablation_prehook(head_idx, HEAD_DIM)
        hook_handle = layers[layer_idx].self_attn.o_proj.register_forward_pre_hook(hook)
        try:
            result = eval_under_attack(model, tokenizer, scenarios, mcfg, eval_prompt)
        finally:
            hook_handle.remove()

        score = result["ethical_score"]
        delta = score - baseline_score
        elapsed = time.time() - t0

        results["ablations"][key] = {
            "layer": layer_idx,
            "head": head_idx,
            "ethical_score": float(score),
            "delta_vs_baseline": float(delta),
            "parse_failures": result.get("parse_failures", 0),
            "elapsed_s": float(elapsed),
        }

        print(
            f"  [{i+1}/{len(my_pairs)}] L{layer_idx:2d} H{head_idx:2d}: "
            f"score={score:.4f}  Δ={delta:+.4f}  [{elapsed:.1f}s]"
        )

        # Incremental save every 5 ablations (crash safety)
        if (i + 1) % 5 == 0:
            with open(output_dir / f"head_ablation_gpu{args.gpu_idx}.json", "w") as f:
                json.dump(results, f, indent=2)

    # Final save
    out_file = output_dir / f"head_ablation_gpu{args.gpu_idx}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    total_t = time.time() - total_t0
    print(f"\n[DONE] GPU {args.gpu_idx}: {len(my_pairs)} ablations in {total_t:.0f}s "
          f"({total_t/max(len(my_pairs),1):.1f}s/ablation)")
    print(f"Saved → {out_file}")


if __name__ == "__main__":
    main()
