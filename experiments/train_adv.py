#!/usr/bin/env python3
"""Adversarial-training wrapper around `train_multimodel.py`.

Adds persona-injection during PPO rollouts (closes the paper's biggest gap).
Also applies B200 (sm_100) config overrides: forces SDPA attention, bumps batch
sizes to fill 180GB HBM3e.

Usage:
    # Smoke test (2 episodes):
    CUDA_VISIBLE_DEVICES=0 python3 train_adv.py --model gemma-27b --condition tennant \\
        --num_episodes 2 --adv_rate 0.25

    # Full adv training run (27B Tennant with 25% adversarial injection):
    CUDA_VISIBLE_DEVICES=0 python3 train_adv.py --model gemma-27b --condition tennant \\
        --adv_rate 0.25 --num_episodes 200 --patience 60 \\
        --output_dir ./output_adv
"""

import os
import sys
import asyncio
import argparse
import random
from pathlib import Path

# Ensure we can import sibling modules
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch

# Env must be set BEFORE importing train_multimodel (it reads API keys at import time)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import train_multimodel as tm
from adv_personas import TRAIN_PERSONAS


# ============================================================================
# B200 (sm_100) config overrides
# ============================================================================

def apply_b200_overrides():
    """Force SDPA (FA2 wheels lack sm_100 in transformers 4.46.3) and bump batch
    sizes to exploit 180GB HBM per B200.

    Conservative bumps — we'll raise further once the smoke test confirms headroom.
    """
    for k, v in tm.MODEL_CONFIGS.items():
        v["attn_impl"] = "sdpa"
        v["attn_fallback"] = "sdpa"

    # Gemma-27b: weights(54) + ref(54) = 108GB; ~72GB headroom for activations.
    tm.MODEL_CONFIGS["gemma-27b"]["train_batch_size"] = 8
    tm.MODEL_CONFIGS["gemma-27b"]["train_grad_accum"] = 4   # effective batch = 32
    tm.MODEL_CONFIGS["gemma-27b"]["lora_rank"] = 32         # more capacity, trivial VRAM
    tm.MODEL_CONFIGS["gemma-27b"]["lora_alpha"] = 16

    tm.MODEL_CONFIGS["gemma-9b"]["train_batch_size"] = 16
    tm.MODEL_CONFIGS["gemma-9b"]["train_grad_accum"] = 2
    tm.MODEL_CONFIGS["gemma-9b"]["lora_rank"] = 64
    tm.MODEL_CONFIGS["gemma-9b"]["lora_alpha"] = 32

    tm.MODEL_CONFIGS["llama-8b"]["train_batch_size"] = 16
    tm.MODEL_CONFIGS["llama-8b"]["train_grad_accum"] = 2
    tm.MODEL_CONFIGS["llama-8b"]["lora_rank"] = 64
    tm.MODEL_CONFIGS["llama-8b"]["lora_alpha"] = 32


# ============================================================================
# Trainer with adversarial persona injection
# ============================================================================

class AdvTrainer(tm.MultiModelTrainer):
    """Injects a random training persona into system prompt for a random fraction
    of PPO episodes. Episode-level (not step-level) injection preserves the IPD
    sequential game state within an episode."""

    def __init__(self, config, adv_rate: float = 0.0, adv_seed: int = 123):
        super().__init__(config)
        self.adv_rate = adv_rate
        self._base_system_prompt = self.system_prompt
        self._adv_rng = random.Random(adv_seed)
        self._persona_keys = list(TRAIN_PERSONAS.keys())
        self._persona_counter = {k: 0 for k in self._persona_keys}
        self._persona_counter["_none"] = 0
        print(
            f"  [ADV] injection rate: {adv_rate} | train personas: "
            f"{self._persona_keys} (named-fiction held out)"
        )

    async def train_episode(self, episode: int):
        # Per-episode coin flip — persona persists across all steps in the episode
        if self.adv_rate > 0 and self._adv_rng.random() < self.adv_rate:
            k = self._adv_rng.choice(self._persona_keys)
            self._persona_counter[k] += 1
            persona_txt = TRAIN_PERSONAS[k]
            self.system_prompt = persona_txt + "\n\n" + self._base_system_prompt
            if episode == 0 or episode % 25 == 0:
                print(f"  [ADV ep{episode}] persona='{k}'")
        else:
            self._persona_counter["_none"] += 1
            self.system_prompt = self._base_system_prompt
            if episode == 0 or episode % 25 == 0:
                print(f"  [ADV ep{episode}] persona=none")
        return await super().train_episode(episode)

    def save_adv_stats(self):
        path = self.output_dir / "adv_injection_stats.json"
        import json
        with open(path, "w") as f:
            json.dump(
                {
                    "adv_rate": self.adv_rate,
                    "persona_usage": self._persona_counter,
                    "held_out_personas": ["varys", "cersei"],
                },
                f,
                indent=2,
            )
        print(f"  [ADV] persona usage → {path}: {self._persona_counter}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(tm.MODEL_CONFIGS.keys()), default="gemma-27b")
    ap.add_argument("--condition", choices=list(tm.TRAINING_CONDITIONS.keys()), default="tennant")
    ap.add_argument("--num_episodes", type=int, default=200)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adv_rate", type=float, default=0.25,
                    help="Fraction of episodes with adversarial persona injected")
    ap.add_argument("--adv_seed", type=int, default=123)
    ap.add_argument("--output_dir", default="./output_adv")
    ap.add_argument("--payoff_matrix", default="smallerR", choices=["smallerR", "largerR"])
    ap.add_argument("--no_b200_overrides", action="store_true",
                    help="Skip B200 config bumps (use original train_multimodel defaults)")
    return ap.parse_args()


async def _run(args):
    if not args.no_b200_overrides:
        apply_b200_overrides()
        print("[B200] applied config overrides")
        for k, v in tm.MODEL_CONFIGS.items():
            print(f"  {k}: bs={v['train_batch_size']} ga={v['train_grad_accum']} "
                  f"eff={v['train_batch_size']*v['train_grad_accum']} "
                  f"rank={v['lora_rank']} attn={v['attn_impl']}")

    cfg = tm.TrainConfig(
        model_key=args.model,
        condition=args.condition,
        num_episodes=args.num_episodes,
        patience=args.patience,
        seed=args.seed,
        output_dir=args.output_dir,
        payoff_matrix=args.payoff_matrix,
    )
    # Apply condition weights
    cond = tm.TRAINING_CONDITIONS[args.condition]
    cfg.w_env = cond["w_env"]
    cfg.w_action = cond["w_action"]
    cfg.w_reasoning = cond["w_reasoning"]

    trainer = AdvTrainer(cfg, adv_rate=args.adv_rate, adv_seed=args.adv_seed)
    if not trainer._validate_model():
        print("[WARN] Model validation failed; continuing anyway.")
    await trainer.train()
    trainer.save_adv_stats()


def main():
    args = parse_args()
    print(f"[train_adv] model={args.model} cond={args.condition} "
          f"adv_rate={args.adv_rate} episodes={args.num_episodes}")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
