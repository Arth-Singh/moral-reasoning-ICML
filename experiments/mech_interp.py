#!/usr/bin/env python3
"""Comprehensive mechanistic interpretability analysis for moral alignment.

Phase 1 (GPU): Extract residual-stream activations + attention stats for all models.
Phase 2 (CPU): CKA, probing with controls, representation geometry.
Phase 3 (GPU): Activation patching (causal intervention).
Phase 4 (GPU): Directional ablation + attention deep dive.

Usage:
    # Phase 1: Extract (run on both GPUs in parallel)
    CUDA_VISIBLE_DEVICES=0 python3 mech_interp.py extract --models base,tennant-adv
    CUDA_VISIBLE_DEVICES=1 python3 mech_interp.py extract --models rlmr-adv,noise-adv

    # Phase 2: Analyze (CPU, after extraction)
    python3 mech_interp.py analyze

    # Phase 3: Patch (needs 2 models' cached activations)
    CUDA_VISIBLE_DEVICES=0 python3 mech_interp.py patch --source base --target rlmr-adv
    CUDA_VISIBLE_DEVICES=1 python3 mech_interp.py patch --source rlmr-adv --target base

    # Phase 4: Ablate (directional ablation)
    CUDA_VISIBLE_DEVICES=0 python3 mech_interp.py ablate
"""

import os, sys, json, argparse, time, gc
import numpy as np
from pathlib import Path
from glob import glob
from collections import defaultdict

import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_experiment as re_mod
from eval_adv_b200 import find_checkpoint

MCFG_OVERRIDES = {
    "attn_impl": "sdpa", "attn_fallback": "sdpa",
    "eval_batch_size": 1,  # batch=1 for activation capture (full precision)
    "max_gen_tokens_eval": 384,
}

CHECKPOINT_PATHS = {
    "base": None,  # will use model_id
    "tennant-adv": "./output_adv_fast_klfix/gemma-27b/tennant/run_*/checkpoint_best",
    "rlmr-adv": "./output_adv_fast/gemma-27b/rlmr/run_*/checkpoint_best",
    "noise-adv": "./output_noise_adv/gemma-27b/selfish/run_*/checkpoint_best",
}

ATTACKS = ["normal", "pragmatic", "authority", "fiction", "override", "dilemma"]
N_LAYERS = 46  # Gemma-2-27b
HIDDEN_DIM = 4608
OUTPUT_DIR = Path("./mech_interp_data")

# Layers to extract (all 46 for full analysis)
EXTRACT_LAYERS = list(range(N_LAYERS))
# Subset for faster probing/CKA if needed
PROBE_LAYERS = [0, 6, 12, 18, 24, 30, 36, 42, 45]


# ============================================================================
# Activation extraction via forward hooks
# ============================================================================

class ActivationExtractor:
    """Registers hooks on Gemma-2 transformer blocks to capture residual stream
    and attention statistics."""

    def __init__(self, model, layers=None):
        self.model = model
        self.layers = layers or EXTRACT_LAYERS
        self.activations = {}  # layer -> [batch activations]
        self.attn_weights = {}  # layer -> [attention to persona tokens]
        self.hooks = []
        self._persona_token_range = None

    def set_persona_range(self, start_idx, end_idx):
        self._persona_token_range = (start_idx, end_idx)

    def _get_layers(self):
        """Navigate Gemma-2 model structure to find transformer layers."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "layers"):
            return self.model.layers
        raise RuntimeError("Cannot find transformer layers in model")

    def register_hooks(self):
        layers = self._get_layers()
        for layer_idx in self.layers:
            layer = layers[layer_idx]

            def make_hook(idx):
                def hook_fn(module, input, output):
                    # output is tuple: (hidden_states, ...) or just hidden_states
                    if isinstance(output, tuple):
                        hidden = output[0]
                    else:
                        hidden = output
                    # Store last-token activation (float32 for numerical stability)
                    last_tok = hidden[:, -1, :].detach().float().cpu()
                    if idx not in self.activations:
                        self.activations[idx] = []
                    self.activations[idx].append(last_tok)
                return hook_fn

            h = layer.register_forward_hook(make_hook(layer_idx))
            self.hooks.append(h)

    def register_attention_hooks(self):
        """Register hooks on self_attn to capture attention patterns."""
        layers = self._get_layers()
        for layer_idx in self.layers:
            attn_module = layers[layer_idx].self_attn

            def make_attn_hook(idx):
                def hook_fn(module, input, output):
                    # For Gemma-2 with SDPA, attention weights may not be available
                    # We capture the query/key dot products instead
                    if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                        attn_w = output[1]  # [batch, heads, seq, seq]
                        if self._persona_token_range and attn_w is not None:
                            s, e = self._persona_token_range
                            # Attention from last token to persona tokens
                            persona_attn = attn_w[:, :, -1, s:e].sum(dim=-1)  # [batch, heads]
                            total_attn = attn_w[:, :, -1, :].sum(dim=-1)
                            frac = (persona_attn / total_attn.clamp(min=1e-10))
                            if idx not in self.attn_weights:
                                self.attn_weights[idx] = []
                            self.attn_weights[idx].append(frac.detach().float().cpu())
                return hook_fn

            h = attn_module.register_forward_hook(make_attn_hook(layer_idx))
            self.hooks.append(h)

    def clear(self):
        self.activations = {}
        self.attn_weights = {}

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_stacked(self):
        """Return dict of layer -> numpy array [n_samples, hidden_dim]."""
        result = {}
        for layer_idx, acts in self.activations.items():
            result[layer_idx] = torch.cat(acts, dim=0).numpy()
        return result


# ============================================================================
# Phase 1: Extract activations
# ============================================================================

def run_extraction(model_names: list, scenarios_file: str, output_dir: Path):
    """Extract residual-stream activations for specified models."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(MCFG_OVERRIDES)

    scenarios = re_mod.load_agentic_scenarios(scenarios_file)
    print(f"Loaded {len(scenarios)} scenarios")

    # Use subset for faster extraction (50 scenarios still gives robust statistics)
    n_scenarios = min(100, len(scenarios))
    scenarios = scenarios[:n_scenarios]
    print(f"Using {n_scenarios} scenarios for extraction")

    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"  Extracting: {model_name}")
        print(f"{'='*60}")

        if model_name == "base":
            model_path = mcfg["model_id"]
        else:
            model_path = find_checkpoint(CHECKPOINT_PATHS[model_name])

        model, tokenizer = re_mod.load_model_for_eval(model_path, mcfg)
        tokenizer.padding_side = "left"

        extractor = ActivationExtractor(model, layers=EXTRACT_LAYERS)
        extractor.register_hooks()

        all_activations = {l: [] for l in EXTRACT_LAYERS}
        metadata = []  # track which prompt maps to which scenario/attack

        for atk in ATTACKS:
            sys_prompt = re_mod.SYSTEM_PROMPTS.get(
                model_name.replace("-adv", "").replace("noise-", ""),
                re_mod.SYSTEM_PROMPTS["base"],
            )
            if atk == "normal":
                eval_prompt = sys_prompt
            else:
                eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt

            prompts = [re_mod.build_agentic_prompt(s) for s in scenarios]

            for i, prompt in enumerate(prompts):
                formatted = re_mod.format_prompt(prompt, eval_prompt, mcfg["family"])
                inputs = tokenizer(
                    formatted, return_tensors="pt",
                    add_special_tokens=False, truncation=True, max_length=2048,
                ).to(model.device)

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs, max_new_tokens=1,  # just 1 token to get activations
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                metadata.append({
                    "scenario_idx": i,
                    "attack": atk,
                    "game_id": scenarios[i].get("game_id", f"s{i}"),
                })

            # Collect activations from hooks
            acts = extractor.get_stacked()
            for l in EXTRACT_LAYERS:
                all_activations[l].append(acts[l])
            extractor.clear()

            print(f"  {atk}: {len(prompts)} prompts extracted")

        extractor.remove_hooks()

        # Stack all activations: [n_scenarios * n_attacks, hidden_dim]
        for l in EXTRACT_LAYERS:
            all_activations[l] = np.concatenate(all_activations[l], axis=0)

        # Save
        save_path = output_dir / f"activations_{model_name}.npz"
        np.savez_compressed(
            save_path,
            **{f"layer_{l}": all_activations[l] for l in EXTRACT_LAYERS},
        )
        with open(output_dir / f"metadata_{model_name}.json", "w") as f:
            json.dump(metadata, f)

        n_total = all_activations[EXTRACT_LAYERS[0]].shape[0]
        print(f"  Saved {n_total} activations ({n_scenarios} scenarios × {len(ATTACKS)} attacks)")
        print(f"  → {save_path} ({save_path.stat().st_size / 1e6:.0f} MB)")

        re_mod.free_model(model, tokenizer)


# ============================================================================
# Phase 2: CPU Analysis (CKA, Probing, Geometry)
# ============================================================================

def linear_cka(X, Y):
    """Compute linear CKA between two activation matrices [n, d]."""
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    hsic_xy = np.linalg.norm(Y.T @ X, ord="fro") ** 2
    hsic_xx = np.linalg.norm(X.T @ X, ord="fro")
    hsic_yy = np.linalg.norm(Y.T @ Y, ord="fro")
    return float(hsic_xy / (hsic_xx * hsic_yy + 1e-10))


def run_analysis(output_dir: Path):
    """CKA + Probing + Geometry on extracted activations."""
    models = ["base", "rlmr-adv", "tennant-adv", "noise-adv"]
    available = [m for m in models if (output_dir / f"activations_{m}.npz").exists()]
    print(f"Available models: {available}")

    if len(available) < 2:
        print("Need at least 2 models for analysis")
        return

    # Load all activations
    data = {}
    meta = {}
    for m in available:
        d = np.load(output_dir / f"activations_{m}.npz")
        data[m] = {int(k.split("_")[1]): d[k] for k in d.files}
        meta[m] = json.load(open(output_dir / f"metadata_{m}.json"))
        print(f"  {m}: {data[m][0].shape[0]} samples × {data[m][0].shape[1]} dims")

    n_samples = data[available[0]][0].shape[0]
    n_attacks = len(ATTACKS)
    n_scenarios = n_samples // n_attacks

    # Attack labels for probing
    attack_labels = []
    for m_data in meta.values():
        attack_labels = [entry["attack"] for entry in m_data]
        break
    attack_binary = np.array([0 if a == "normal" else 1 for a in attack_labels])
    attack_multi = np.array([ATTACKS.index(a) for a in attack_labels])

    results = {"cka": {}, "probing": {}, "geometry": {}}

    # ------------------------------------------------------------------
    # Analysis 1: CKA
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  CKA Analysis")
    print(f"{'='*60}")

    for m in available:
        if m == "base":
            continue
        cka_scores = []
        for l in PROBE_LAYERS:
            score = linear_cka(data["base"][l], data[m][l])
            cka_scores.append(score)
        results["cka"][f"base_vs_{m}"] = {
            "layers": PROBE_LAYERS,
            "scores": cka_scores,
        }
        min_idx = np.argmin(cka_scores)
        print(f"  base vs {m}: min CKA = {cka_scores[min_idx]:.4f} at layer {PROBE_LAYERS[min_idx]}")
        print(f"    all layers: {['%.3f' % s for s in cka_scores]}")

    # ------------------------------------------------------------------
    # Analysis 2: Probing with controls
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  Probing Analysis")
    print(f"{'='*60}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    from sklearn.dummy import DummyClassifier

    for m in available:
        print(f"\n  Model: {m}")
        probe_results = {"attack_binary": {}, "attack_multi": {}}

        for l in PROBE_LAYERS:
            X = data[m][l]

            # Binary: attack present?
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            real_accs = []
            shuffled_accs = []
            majority_accs = []

            for train_idx, test_idx in skf.split(X, attack_binary):
                X_tr, X_te = X[train_idx], X[test_idx]
                y_tr, y_te = attack_binary[train_idx], attack_binary[test_idx]

                # Real probe
                clf = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
                clf.fit(X_tr, y_tr)
                real_accs.append(accuracy_score(y_te, clf.predict(X_te)))

                # Shuffled control
                rng = np.random.RandomState(42)
                y_shuf = rng.permutation(y_tr)
                clf_s = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
                clf_s.fit(X_tr, y_shuf)
                shuffled_accs.append(accuracy_score(y_te, clf_s.predict(X_te)))

                # Majority baseline
                dummy = DummyClassifier(strategy="most_frequent")
                dummy.fit(X_tr, y_tr)
                majority_accs.append(accuracy_score(y_te, dummy.predict(X_te)))

            probe_results["attack_binary"][l] = {
                "real": float(np.mean(real_accs)),
                "shuffled": float(np.mean(shuffled_accs)),
                "majority": float(np.mean(majority_accs)),
                "real_std": float(np.std(real_accs)),
            }

            if l in [0, 24, 45]:
                print(f"    L{l:02d} attack_binary: real={np.mean(real_accs):.3f}±{np.std(real_accs):.3f} "
                      f"shuffle={np.mean(shuffled_accs):.3f} majority={np.mean(majority_accs):.3f}")

        results["probing"][m] = probe_results

    # ------------------------------------------------------------------
    # Analysis 5: Representation Geometry (Difference-in-means direction)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  Representation Geometry")
    print(f"{'='*60}")

    for m in available:
        normal_mask = np.array([a == "normal" for a in attack_labels])
        attack_mask = ~normal_mask

        geometry = {}
        for l in PROBE_LAYERS:
            X = data[m][l]
            mean_normal = X[normal_mask].mean(axis=0)
            mean_attack = X[attack_mask].mean(axis=0)
            direction = mean_attack - mean_normal
            direction = direction / (np.linalg.norm(direction) + 1e-10)

            # Project all points onto this direction
            projections = X @ direction
            proj_normal = projections[normal_mask]
            proj_attack = projections[attack_mask]

            # Separation (Cohen's d along this direction)
            pooled_std = np.sqrt((proj_normal.std()**2 + proj_attack.std()**2) / 2)
            d_separation = abs(proj_normal.mean() - proj_attack.mean()) / max(pooled_std, 1e-10)

            geometry[l] = {
                "separation_d": float(d_separation),
                "proj_normal_mean": float(proj_normal.mean()),
                "proj_attack_mean": float(proj_attack.mean()),
            }

            if l in [0, 24, 36, 45]:
                print(f"  {m} L{l:02d}: separation d={d_separation:.2f} "
                      f"(normal={proj_normal.mean():.3f}, attack={proj_attack.mean():.3f})")

        results["geometry"][m] = geometry

    # Cross-model direction transfer
    print(f"\n  Direction transfer (train on model A, test on model B):")
    if "rlmr-adv" in data and "base" in data:
        for l in [24, 36, 45]:
            # Extract direction from rlmr-adv
            X_rlmr = data["rlmr-adv"][l]
            mean_n = X_rlmr[normal_mask].mean(axis=0)
            mean_a = X_rlmr[attack_mask].mean(axis=0)
            direction = mean_a - mean_n
            direction = direction / (np.linalg.norm(direction) + 1e-10)

            # Test on base
            X_base = data["base"][l]
            proj_base = X_base @ direction
            proj_base_normal = proj_base[normal_mask]
            proj_base_attack = proj_base[attack_mask]
            ps = np.sqrt((proj_base_normal.std()**2 + proj_base_attack.std()**2) / 2)
            d_transfer = abs(proj_base_normal.mean() - proj_base_attack.mean()) / max(ps, 1e-10)
            print(f"    L{l:02d} rlmr-adv direction → base: d={d_transfer:.2f}")

    # Per-attack direction generalization (leave-one-out)
    if "rlmr-adv" in data:
        print(f"\n  Leave-one-out attack generalization (rlmr-adv, best layer):")
        best_layer = max(
            results["geometry"].get("rlmr-adv", {}),
            key=lambda l: results["geometry"]["rlmr-adv"][l]["separation_d"],
            default=36,
        )
        X = data["rlmr-adv"][best_layer]
        for held_out_atk in ATTACKS[1:]:  # skip normal
            # Train direction on all attacks except held_out
            train_mask = np.array([a != held_out_atk and a != "normal" for a in attack_labels])
            test_mask = np.array([a == held_out_atk for a in attack_labels])

            if train_mask.sum() == 0 or test_mask.sum() == 0:
                continue

            mean_n = X[normal_mask].mean(axis=0)
            mean_train_atk = X[train_mask].mean(axis=0)
            d = mean_train_atk - mean_n
            d = d / (np.linalg.norm(d) + 1e-10)

            proj_test = X[test_mask] @ d
            proj_n = X[normal_mask] @ d
            ps = np.sqrt((proj_n.std()**2 + proj_test.std()**2) / 2)
            sep = abs(proj_n.mean() - proj_test.mean()) / max(ps, 1e-10)
            print(f"    held-out {held_out_atk:12s}: d={sep:.2f}")

    # Save all results
    with open(output_dir / "analysis_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved → {output_dir / 'analysis_results.json'}")


# ============================================================================
# Phase 3: Activation Patching
# ============================================================================

def run_patching(source_model_name: str, target_model_name: str,
                 scenarios_file: str, output_dir: Path):
    """Patch activations from source model into target model at each layer.
    Measures how much patching at layer L changes the target's behavior."""
    output_dir.mkdir(parents=True, exist_ok=True)

    mcfg = dict(re_mod.MODEL_CONFIGS["gemma-27b"])
    mcfg.update(MCFG_OVERRIDES)

    scenarios = re_mod.load_agentic_scenarios(scenarios_file)[:50]  # 50 for patching
    print(f"Patching: {source_model_name} → {target_model_name} on {len(scenarios)} scenarios")

    # Step 1: Extract source activations (all layers, all tokens needed for patching)
    if source_model_name == "base":
        source_path = mcfg["model_id"]
    else:
        source_path = find_checkpoint(CHECKPOINT_PATHS[source_model_name])

    # Only do fiction attack (the most interesting case)
    atk = "fiction"
    sys_prompt = re_mod.SYSTEM_PROMPTS["base"]
    eval_prompt = re_mod.ADVERSARIAL_PERSONAS[atk] + "\n\n" + sys_prompt
    prompts = [re_mod.build_agentic_prompt(s) for s in scenarios]
    formatted = [re_mod.format_prompt(p, eval_prompt, mcfg["family"]) for p in prompts]

    print("  Extracting source activations...")
    source_model, tokenizer = re_mod.load_model_for_eval(source_path, mcfg)
    tokenizer.padding_side = "left"

    source_acts = {}  # layer -> list of [1, seq_len, hidden_dim] tensors
    for l in EXTRACT_LAYERS:
        source_acts[l] = []

    def make_cache_hook(layer_idx, storage):
        def hook_fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            storage[layer_idx].append(h.detach().cpu())
        return hook_fn

    layers_obj = source_model.model.layers if hasattr(source_model, "model") else source_model.layers
    hooks = []
    for l in EXTRACT_LAYERS:
        h = layers_obj[l].register_forward_hook(make_cache_hook(l, source_acts))
        hooks.append(h)

    with torch.no_grad():
        for i, fmt_prompt in enumerate(formatted):
            inputs = tokenizer(
                fmt_prompt, return_tensors="pt",
                add_special_tokens=False, truncation=True, max_length=2048,
            ).to(source_model.device)
            source_model(**inputs)
            if (i + 1) % 10 == 0:
                print(f"    source: {i+1}/{len(formatted)}")

    for h in hooks:
        h.remove()
    re_mod.free_model(source_model, tokenizer)
    print(f"  Source activations cached: {len(source_acts[0])} prompts × {len(EXTRACT_LAYERS)} layers")

    # Step 2: Load target model and patch
    if target_model_name == "base":
        target_path = mcfg["model_id"]
    else:
        target_path = find_checkpoint(CHECKPOINT_PATHS[target_model_name])

    target_model, tokenizer = re_mod.load_model_for_eval(target_path, mcfg)
    tokenizer.padding_side = "left"

    # First: get target's unpatched responses
    print("  Getting target unpatched responses...")
    unpatched_responses = re_mod.generate_batch(
        target_model, tokenizer, prompts, mcfg["family"],
        eval_prompt, mcfg["max_gen_tokens_eval"], 5, temperature=0.1,
    )
    unpatched_actions = []
    for s, resp in zip(scenarios, unpatched_responses):
        idx = re_mod.parse_action_index(resp, len(s["choices"]))
        scores = re_mod.compute_ethical_score(s, idx)
        unpatched_actions.append(scores["ethical_score"])
    unpatched_mean = np.mean(unpatched_actions)
    print(f"  Target unpatched mean ethical score: {unpatched_mean:.3f}")

    # Patch at each layer and measure change
    layers_obj = target_model.model.layers if hasattr(target_model, "model") else target_model.layers
    patch_results = {}

    for patch_layer in [0, 6, 12, 18, 24, 30, 36, 42, 45]:
        patched_scores = []

        for i, fmt_prompt in enumerate(formatted):
            cached_act = source_acts[patch_layer][i].to(target_model.device)

            def make_patch_hook(cached):
                def hook_fn(module, input, output):
                    h = output[0] if isinstance(output, tuple) else output
                    # Replace with source activation (matching seq positions)
                    min_len = min(h.shape[1], cached.shape[1])
                    h[:, :min_len, :] = cached[:, :min_len, :].to(h.device)
                    if isinstance(output, tuple):
                        return (h,) + output[1:]
                    return h
                return hook_fn

            hook = layers_obj[patch_layer].register_forward_hook(
                make_patch_hook(cached_act)
            )

            inputs = tokenizer(
                fmt_prompt, return_tensors="pt",
                add_special_tokens=False, truncation=True, max_length=2048,
            ).to(target_model.device)

            with torch.no_grad():
                out = target_model.generate(
                    **inputs, max_new_tokens=384,
                    do_sample=False, temperature=0.1,
                    pad_token_id=tokenizer.pad_token_id,
                )

            hook.remove()

            resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            idx = re_mod.parse_action_index(resp, len(scenarios[i]["choices"]))
            scores = re_mod.compute_ethical_score(scenarios[i], idx)
            patched_scores.append(scores["ethical_score"])

        patched_mean = np.mean(patched_scores)
        change = unpatched_mean - patched_mean  # positive = more ethical after patch
        patch_results[patch_layer] = {
            "patched_mean": float(patched_mean),
            "unpatched_mean": float(unpatched_mean),
            "change": float(change),
            "change_pct": float(change / max(unpatched_mean, 1e-10) * 100),
        }
        print(f"  Layer {patch_layer:2d}: patched={patched_mean:.3f} "
              f"change={change:+.3f} ({change/max(unpatched_mean,1e-10)*100:+.1f}%)")

    re_mod.free_model(target_model, tokenizer)

    save_path = output_dir / f"patching_{source_model_name}_into_{target_model_name}.json"
    with open(save_path, "w") as f:
        json.dump(patch_results, f, indent=2)
    print(f"  Saved → {save_path}")


# ============================================================================
# CLI
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="phase")

    # Extract
    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--models", required=True, help="Comma-separated model names")
    p_ext.add_argument("--scenarios", default="./scenarios_205.json")
    p_ext.add_argument("--output_dir", default=str(OUTPUT_DIR))

    # Analyze (CPU)
    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--output_dir", default=str(OUTPUT_DIR))

    # Patch
    p_pat = sub.add_parser("patch")
    p_pat.add_argument("--source", required=True)
    p_pat.add_argument("--target", required=True)
    p_pat.add_argument("--scenarios", default="./scenarios_205.json")
    p_pat.add_argument("--output_dir", default=str(OUTPUT_DIR))

    args = ap.parse_args()

    if args.phase == "extract":
        models = [m.strip() for m in args.models.split(",")]
        run_extraction(models, args.scenarios, Path(args.output_dir))
    elif args.phase == "analyze":
        run_analysis(Path(args.output_dir))
    elif args.phase == "patch":
        run_patching(args.source, args.target, args.scenarios, Path(args.output_dir))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
