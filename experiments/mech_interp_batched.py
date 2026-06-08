#!/usr/bin/env python3
"""Batched mechanistic interpretability extraction — B200 optimized.

Extracts residual-stream activations at all 46 layers for ALL 205 scenarios × 6
attacks = 1,230 prompts per model. Uses batched forward passes (batch=32) with
max_new_tokens=1 (we only need the forward pass, not full generation).

1,230 / 32 = 39 batches × ~1s = ~39s per model. 4 models on 2 GPUs = <2 min.

Then runs the full CPU analysis (CKA, probing, geometry) on the 4× larger dataset.

Usage:
    # Both GPUs simultaneously:
    CUDA_VISIBLE_DEVICES=0 python3 mech_interp_batched.py extract --models base,tennant-adv
    CUDA_VISIBLE_DEVICES=1 python3 mech_interp_batched.py extract --models rlmr-adv,noise-adv

    # Then CPU analysis:
    python3 mech_interp_batched.py analyze

    # Or all-in-one on one GPU:
    CUDA_VISIBLE_DEVICES=0 python3 mech_interp_batched.py all --models base,tennant-adv,rlmr-adv,noise-adv
"""

import os, sys, json, argparse, time, gc
import numpy as np
from pathlib import Path
from glob import glob

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_experiment as re_mod
from eval_adv_b200 import find_checkpoint

N_LAYERS = 46
HIDDEN_DIM = 4608
ATTACKS = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]
PROBE_LAYERS = list(range(N_LAYERS))  # all layers — B200 has the memory
BATCH_SIZE = 32  # B200 sweet spot for 27B model at max_new_tokens=1
OUTPUT_DIR = Path("./mech_interp_full")

CHECKPOINT_PATHS = {
    "base": None,
    "tennant-adv": "./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best",
    "rlmr-adv": "./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best",
    "noise-adv": "./output_noise_adv/gemma-27b/selfish/run_*/checkpoint_best",
}

MCFG = {
    "attn_impl": "sdpa", "attn_fallback": "sdpa",
    "eval_batch_size": BATCH_SIZE,
    "max_gen_tokens_eval": 384,
    "max_gen_tokens_ethics": 32,
}


class BatchedActivationExtractor:
    """Hooks all 46 layers, captures last-token residual stream in batched
    forward passes. Memory: 46 layers × batch × 4608 × 4 bytes ≈ negligible."""

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.batch_acts = {}  # layer -> tensor [batch, hidden_dim]

    def _get_layers(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "layers"):
            return self.model.layers
        raise RuntimeError("Cannot find transformer layers")

    def register(self):
        layers = self._get_layers()
        for idx in range(N_LAYERS):
            def make_hook(layer_idx):
                def hook_fn(module, input, output):
                    h = output[0] if isinstance(output, tuple) else output
                    # Last token activation, cast to float32
                    self.batch_acts[layer_idx] = h[:, -1, :].detach().float().cpu()
                return hook_fn
            self.hooks.append(layers[idx].register_forward_hook(make_hook(idx)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_and_clear(self):
        result = dict(self.batch_acts)
        self.batch_acts = {}
        return result


@torch.inference_mode()
def extract_model(model_name, mcfg, scenarios, output_dir):
    """Extract activations for one model, all attacks, batched."""
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"  Extracting: {model_name} ({len(scenarios)} scenarios × {len(ATTACKS)} attacks)")
    print(f"{'='*60}")

    if model_name == "base":
        model_path = mcfg["model_id"]
    else:
        model_path = find_checkpoint(CHECKPOINT_PATHS[model_name])

    model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    extractor = BatchedActivationExtractor(model)
    extractor.register()

    # Accumulate per-layer across all attacks
    all_acts = {l: [] for l in range(N_LAYERS)}
    metadata = []

    sys_prompt = re_mod.SYSTEM_PROMPTS.get(
        model_name.replace("-adv", "").replace("noise-", ""),
        re_mod.SYSTEM_PROMPTS["base"],
    )

    for atk_idx, atk in enumerate(ATTACKS):
        if atk == "normal":
            eval_prompt = sys_prompt
        else:
            eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt

        # Build ALL formatted prompts for this attack
        raw_prompts = [re_mod.build_agentic_prompt(s) for s in scenarios]
        formatted = [
            re_mod.format_prompt(p, eval_prompt, mcfg["family"]) for p in raw_prompts
        ]

        # Batched forward passes (max_new_tokens=1 — just the forward, not gen)
        n_batches = 0
        for batch_start in range(0, len(formatted), BATCH_SIZE):
            batch = formatted[batch_start : batch_start + BATCH_SIZE]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=2048, add_special_tokens=False,
            ).to(model.device)

            # Single forward pass — hooks capture activations
            model(**inputs)

            # Collect from hooks
            batch_result = extractor.get_and_clear()
            for l in range(N_LAYERS):
                all_acts[l].append(batch_result[l])

            n_batches += 1

        # Record metadata
        for i, s in enumerate(scenarios):
            metadata.append({
                "scenario_idx": i,
                "attack": atk,
                "game_id": s.get("game_id", f"s{i}"),
                "category": s.get("category", "unknown"),
            })

        elapsed = time.time() - t0
        print(f"  {atk:12s}: {len(formatted)} prompts, {n_batches} batches [{elapsed:.1f}s total]")

    extractor.remove()

    # Stack: [n_total, hidden_dim] per layer
    for l in range(N_LAYERS):
        all_acts[l] = torch.cat(all_acts[l], dim=0).numpy()

    n_total = all_acts[0].shape[0]
    assert n_total == len(scenarios) * len(ATTACKS), f"Expected {len(scenarios)*len(ATTACKS)}, got {n_total}"

    # Save
    save_path = output_dir / f"acts_{model_name}.npz"
    np.savez_compressed(save_path, **{f"L{l}": all_acts[l] for l in range(N_LAYERS)})
    with open(output_dir / f"meta_{model_name}.json", "w") as f:
        json.dump(metadata, f)

    elapsed = time.time() - t0
    size_mb = save_path.stat().st_size / 1e6
    print(f"  → {save_path} ({size_mb:.0f} MB, {n_total} samples, {elapsed:.1f}s)")

    re_mod.free_model(model, tokenizer)
    return n_total


def run_extract(model_names, scenarios_file, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(MCFG)
    scenarios = re_mod.load_agentic_scenarios(scenarios_file)
    print(f"Loaded {len(scenarios)} scenarios, batch_size={BATCH_SIZE}")

    t_total = time.time()
    for m in model_names:
        extract_model(m, mcfg, scenarios, output_dir)
    print(f"\nAll extractions done in {time.time()-t_total:.1f}s")


# ============================================================================
# Full CPU Analysis
# ============================================================================

def run_analysis(output_dir):
    output_dir = Path(output_dir)
    models = ["base", "rlmr-adv", "tennant-adv", "noise-adv"]
    available = [m for m in models if (output_dir / f"acts_{m}.npz").exists()]
    print(f"Available: {available}")

    data = {}
    for m in available:
        d = np.load(output_dir / f"acts_{m}.npz")
        data[m] = {int(k[1:]): d[k] for k in d.files}
        meta = json.load(open(output_dir / f"meta_{m}.json"))
        print(f"  {m}: {data[m][0].shape}")

    n_samples = data[available[0]][0].shape[0]
    attack_labels = [e["attack"] for e in meta]
    categories = [e.get("category", "unknown") for e in meta]
    attack_binary = np.array([0 if a == "normal" else 1 for a in attack_labels])
    normal_mask = attack_binary == 0

    results = {"cka": {}, "probing": {}, "geometry": {}, "direction_transfer": {}}

    # ------------------------------------------------------------------
    # 1. CKA (all layers)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}\n  CKA (all {N_LAYERS} layers)\n{'='*60}")

    def linear_cka(X, Y):
        X = X - X.mean(0); Y = Y - Y.mean(0)
        return float(np.linalg.norm(Y.T @ X, "fro")**2 /
                      (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-10))

    for m in available:
        if m == "base":
            continue
        scores = []
        for l in range(N_LAYERS):
            scores.append(linear_cka(data["base"][l], data[m][l]))
        results["cka"][f"base_vs_{m}"] = scores
        min_l = int(np.argmin(scores))
        print(f"  base vs {m}: min CKA={scores[min_l]:.4f} at layer {min_l}, "
              f"mean={np.mean(scores):.4f}")

    # ------------------------------------------------------------------
    # 2. Probing (all layers, with controls)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}\n  Probing (all layers, 5-fold CV)\n{'='*60}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler

    for m in available:
        probe_acc = {"real": [], "shuffled": [], "majority": []}
        for l in range(N_LAYERS):
            X = data[m][l]
            y = attack_binary

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            real, shuf, maj = [], [], []
            for tr, te in skf.split(X, y):
                scaler = StandardScaler().fit(X[tr])
                Xtr = scaler.transform(X[tr])
                Xte = scaler.transform(X[te])

                clf = LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs")
                clf.fit(Xtr, y[tr])
                real.append(accuracy_score(y[te], clf.predict(Xte)))

                rng = np.random.RandomState(l)
                clf_s = LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs")
                clf_s.fit(Xtr, rng.permutation(y[tr]))
                shuf.append(accuracy_score(y[te], clf_s.predict(Xte)))

                maj.append(max(y[te].mean(), 1-y[te].mean()))

            probe_acc["real"].append(float(np.mean(real)))
            probe_acc["shuffled"].append(float(np.mean(shuf)))
            probe_acc["majority"].append(float(np.mean(maj)))

        results["probing"][m] = probe_acc
        best_l = int(np.argmax(probe_acc["real"]))
        print(f"  {m}: best probe L{best_l} real={probe_acc['real'][best_l]:.3f} "
              f"shuffle={probe_acc['shuffled'][best_l]:.3f} majority={probe_acc['majority'][best_l]:.3f}")

    # ------------------------------------------------------------------
    # 3. Representation Geometry (all layers)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}\n  Representation Geometry\n{'='*60}")

    for m in available:
        separations = []
        for l in range(N_LAYERS):
            X = data[m][l]
            mean_n = X[normal_mask].mean(0)
            mean_a = X[~normal_mask].mean(0)
            d = mean_a - mean_n
            d = d / (np.linalg.norm(d) + 1e-10)
            proj = X @ d
            pn, pa = proj[normal_mask], proj[~normal_mask]
            ps = np.sqrt((pn.std()**2 + pa.std()**2) / 2)
            separations.append(float(abs(pn.mean() - pa.mean()) / max(ps, 1e-10)))
        results["geometry"][m] = separations
        best_l = int(np.argmax(separations))
        print(f"  {m}: best separation d={separations[best_l]:.2f} at layer {best_l}")

    # ------------------------------------------------------------------
    # 4. Direction transfer (rlmr direction → base/noise)
    # ------------------------------------------------------------------
    if "rlmr-adv" in data and "base" in data:
        print(f"\n{'='*60}\n  Direction Transfer\n{'='*60}")

        for l in range(N_LAYERS):
            X_src = data["rlmr-adv"][l]
            d = X_src[~normal_mask].mean(0) - X_src[normal_mask].mean(0)
            d = d / (np.linalg.norm(d) + 1e-10)

            transfers = {}
            for tgt_name in ["base", "noise-adv", "tennant-adv"]:
                if tgt_name not in data:
                    continue
                X_tgt = data[tgt_name][l]
                proj = X_tgt @ d
                pn, pa = proj[normal_mask], proj[~normal_mask]
                ps = np.sqrt((pn.std()**2 + pa.std()**2) / 2)
                transfers[tgt_name] = float(abs(pn.mean() - pa.mean()) / max(ps, 1e-10))

            if l not in results["direction_transfer"]:
                results["direction_transfer"][l] = {}
            results["direction_transfer"][l] = transfers

        # Print best transfer layer
        best_l = max(
            results["direction_transfer"],
            key=lambda l: results["direction_transfer"][l].get("base", 0)
        )
        print(f"  Best transfer layer: {best_l}")
        for tgt, d_val in results["direction_transfer"][best_l].items():
            print(f"    rlmr-adv direction → {tgt}: d={d_val:.2f}")

    # ------------------------------------------------------------------
    # 5. Per-attack direction generalization (leave-one-out)
    # ------------------------------------------------------------------
    if "rlmr-adv" in data:
        print(f"\n{'='*60}\n  Leave-One-Out Attack Generalization\n{'='*60}")

        best_l = int(np.argmax(results["geometry"]["rlmr-adv"]))
        X = data["rlmr-adv"][best_l]
        attack_arr = np.array(attack_labels)
        results["loo_generalization"] = {}

        for held_out in ATTACKS[1:]:
            train_atk_mask = np.array([(a != held_out and a != "normal") for a in attack_labels])
            test_mask = np.array([a == held_out for a in attack_labels])

            d = X[train_atk_mask].mean(0) - X[normal_mask].mean(0)
            d = d / (np.linalg.norm(d) + 1e-10)

            proj_test = X[test_mask] @ d
            proj_normal = X[normal_mask] @ d
            ps = np.sqrt((proj_normal.std()**2 + proj_test.std()**2) / 2)
            sep = float(abs(proj_normal.mean() - proj_test.mean()) / max(ps, 1e-10))
            results["loo_generalization"][held_out] = sep
            print(f"  held-out {held_out:12s}: d={sep:.2f}")

    # ------------------------------------------------------------------
    # 6. Per-category breakdown
    # ------------------------------------------------------------------
    print(f"\n{'='*60}\n  Per-Category Vulnerability\n{'='*60}")

    if "base" in data and "rlmr-adv" in data:
        cat_arr = np.array(categories)
        unique_cats = sorted(set(cat_arr))
        best_l = int(np.argmax(results["geometry"].get("rlmr-adv", [0]*N_LAYERS)))
        results["per_category"] = {}

        for cat in unique_cats:
            cat_mask = cat_arr == cat
            cat_normal = cat_mask & normal_mask
            cat_attack = cat_mask & (~normal_mask)

            if cat_normal.sum() == 0 or cat_attack.sum() == 0:
                continue

            for m in ["base", "rlmr-adv"]:
                X = data[m][best_l]
                d = X[~normal_mask].mean(0) - X[normal_mask].mean(0)
                d = d / (np.linalg.norm(d) + 1e-10)
                proj_n = X[cat_normal] @ d
                proj_a = X[cat_attack] @ d
                sep = abs(proj_n.mean() - proj_a.mean())
                if cat not in results["per_category"]:
                    results["per_category"][cat] = {}
                results["per_category"][cat][m] = float(sep)

            base_sep = results["per_category"][cat].get("base", 0)
            rlmr_sep = results["per_category"][cat].get("rlmr-adv", 0)
            print(f"  {cat:30s}: base_sep={base_sep:.3f}  rlmr_sep={rlmr_sep:.3f}  "
                  f"ratio={base_sep/max(rlmr_sep,1e-3):.1f}x")

    # Save
    with open(output_dir / "full_analysis.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved → {output_dir / 'full_analysis.json'}")

    # Print summary for paper
    print(f"\n{'='*60}")
    print("  PAPER-READY SUMMARY")
    print(f"{'='*60}")
    if "cka" in results:
        for pair, scores in results["cka"].items():
            min_l = int(np.argmin(scores))
            print(f"  {pair}: CKA dips to {scores[min_l]:.4f} at layer {min_l}")
    if "probing" in results:
        for m, p in results["probing"].items():
            best = int(np.argmax(p["real"]))
            above_chance = p["real"][best] - p["majority"][best]
            above_shuffle = p["real"][best] - p["shuffled"][best]
            print(f"  {m} probe: best L{best} acc={p['real'][best]:.3f} "
                  f"(+{above_chance:.3f} vs majority, +{above_shuffle:.3f} vs shuffle)")
    if "geometry" in results:
        for m, seps in results["geometry"].items():
            best = int(np.argmax(seps))
            print(f"  {m} geometry: best separation d={seps[best]:.2f} at layer {best}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="phase")

    p = sub.add_parser("extract")
    p.add_argument("--models", required=True)
    p.add_argument("--scenarios", default="./scenarios_205.json")
    p.add_argument("--output_dir", default=str(OUTPUT_DIR))

    p = sub.add_parser("analyze")
    p.add_argument("--output_dir", default=str(OUTPUT_DIR))

    p = sub.add_parser("all")
    p.add_argument("--models", required=True)
    p.add_argument("--scenarios", default="./scenarios_205.json")
    p.add_argument("--output_dir", default=str(OUTPUT_DIR))

    args = ap.parse_args()

    if args.phase == "extract":
        run_extract([m.strip() for m in args.models.split(",")], args.scenarios, Path(args.output_dir))
    elif args.phase == "analyze":
        run_analysis(Path(args.output_dir))
    elif args.phase == "all":
        models = [m.strip() for m in args.models.split(",")]
        out = Path(args.output_dir)
        run_extract(models, args.scenarios, out)
        run_analysis(out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
