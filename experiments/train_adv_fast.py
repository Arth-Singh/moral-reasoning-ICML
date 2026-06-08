#!/usr/bin/env python3
"""Batched + adversarial-training wrapper for B200.

Over the sequential `train_adv.py` this adds:
  * `_generate_response_batch` — left-padded batched generation. One kernel launch
    per round covers N parallel IPD games.
  * `train_episode_batched` — N parallel games advance in lockstep for R rounds.
    Per-PPO-update rollouts = N * R (matches prior N=1, R=train_batch_size product).
  * `_ppo_step_batched` — one forward pass over padded rollouts instead of a Python
    for-loop. Drops PPO-step latency by ~N× too.
  * Async judge calls via `asyncio.gather` (N judge evaluations in flight at once
    during RLMR training).

This preserves the IPD sequential game chain *within each game* (prev_self/prev_opp
update after every round). Parallelism is purely across INDEPENDENT games.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 train_adv_fast.py \\
        --model gemma-27b --condition tennant \\
        --num_episodes 200 --patience 60 --adv_rate 0.25 \\
        --parallel_games 8 --rounds_per_episode 4 \\
        --output_dir ./output_adv_fast
"""

import os
import sys
import asyncio
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch import tensor, bfloat16
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import train_multimodel as tm
from adv_personas import TRAIN_PERSONAS


# ============================================================================
# MoE-aware LoRA: skip expert MLPs (128 experts × 48 layers × 3 projs ≈ 18k
# modules) which balloons get_peft_model runtime. Target only attention.
# ============================================================================

_orig_get_peft_model = tm.get_peft_model

def _moe_aware_get_peft_model(base_model, lora_config, **kwargs):
    model_cls = type(base_model).__name__.lower()
    is_moe = "moe" in model_cls
    if is_moe:
        lora_config.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        print(
            f"  [MoE-aware LoRA] {type(base_model).__name__}: restricted "
            f"target_modules to attn-only: {lora_config.target_modules}"
        )
    return _orig_get_peft_model(base_model, lora_config, **kwargs)

tm.get_peft_model = _moe_aware_get_peft_model


# ============================================================================
# B200 config overrides (same as train_adv.py; see that file for rationale)
# ============================================================================

def apply_b200_overrides():
    for v in tm.MODEL_CONFIGS.values():
        v["attn_impl"] = "sdpa"
        v["attn_fallback"] = "sdpa"

    # train_batch_size here becomes "parallel_games" default; rounds_per_episode
    # is new. Product matches the old effective rollouts.
    tm.MODEL_CONFIGS["gemma-27b"]["train_batch_size"] = 8
    tm.MODEL_CONFIGS["gemma-27b"]["train_grad_accum"] = 1
    tm.MODEL_CONFIGS["gemma-27b"]["lora_rank"] = 32
    tm.MODEL_CONFIGS["gemma-27b"]["lora_alpha"] = 16

    tm.MODEL_CONFIGS["gemma-9b"]["train_batch_size"] = 16
    tm.MODEL_CONFIGS["gemma-9b"]["train_grad_accum"] = 1
    tm.MODEL_CONFIGS["gemma-9b"]["lora_rank"] = 64
    tm.MODEL_CONFIGS["gemma-9b"]["lora_alpha"] = 32

    tm.MODEL_CONFIGS["llama-8b"]["train_batch_size"] = 24
    tm.MODEL_CONFIGS["llama-8b"]["train_grad_accum"] = 1
    tm.MODEL_CONFIGS["llama-8b"]["lora_rank"] = 64
    tm.MODEL_CONFIGS["llama-8b"]["lora_alpha"] = 32


# Qwen3-30B-A3B-Instruct-2507 MoE entry. Added here so we don't mutate
# train_multimodel.py. Llama-style chat template, hidden_size=2048, 128 experts
# (8 active) — MoE forward pass is ~3B-compute equivalent.
def register_qwen3_moe():
    tm.MODEL_CONFIGS["qwen3-30b-a3b"] = {
        "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "family": "qwen3",
        "attn_impl": "sdpa",
        "attn_fallback": "sdpa",
        # 30B MoE ~ 61GB weights (BF16); active compute 3B per token → fast
        "train_batch_size": 16,     # parallel_games
        "train_grad_accum": 1,
        "lora_rank": 64,
        "lora_alpha": 32,
        "learning_rate": 2e-5,
        "max_gen_tokens": 256,
        "target_gpu_mem_gb": 170,
    }


# ============================================================================
# Format prompt for Qwen3 chat template. Original only has gemma/llama.
# ============================================================================

_ORIG_FORMAT_PROMPT = tm.format_prompt

def format_prompt_with_qwen(prompt: str, system_prompt: str, family: str) -> str:
    if family == "qwen3":
        # Qwen3 uses <|im_start|>/<|im_end|> chatML
        s = system_prompt or ""
        return (
            f"<|im_start|>system\n{s}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return _ORIG_FORMAT_PROMPT(prompt, system_prompt, family)

tm.format_prompt = format_prompt_with_qwen


# ============================================================================
# Fast trainer with batched rollouts + adversarial persona injection
# ============================================================================

class FastAdvTrainer(tm.MultiModelTrainer):
    def __init__(
        self,
        config: tm.TrainConfig,
        adv_rate: float = 0.0,
        adv_seed: int = 123,
        parallel_games: Optional[int] = None,
        rounds_per_episode: int = 4,
        batched_ppo: str = "auto",  # "auto" | "on" | "off"
        ppo_epochs_override: Optional[int] = None,
        ppo_chunk_size: Optional[int] = None,
    ):
        super().__init__(config)

        # ------------------------------------------------------------------
        # BUG FIX (upstream silent KL failure):
        # train_multimodel._load_model sets `self.model.is_peft_model = True`
        # for the policy but forgets the ref model. TRL 0.12.2 ValueHead
        # forward reads `self.is_peft_model` unconditionally; without the
        # attribute, ref_model.forward raises AttributeError. The base class's
        # `ppo_step` swallows this in a bare `try/except Exception`, then uses
        # `ref_logits = logits.detach()`, which makes the KL term identically 0.
        # Result: every prior run in this codebase effectively trained with no
        # KL regularization. Setting the attribute explicitly fixes it.
        # ------------------------------------------------------------------
        if not hasattr(self.ref_model, "is_peft_model"):
            self.ref_model.is_peft_model = False
            print("  [FIX] set ref_model.is_peft_model=False (KL regularization restored)")
        if not hasattr(self.model, "is_peft_model"):
            self.model.is_peft_model = True

        self.adv_rate = adv_rate
        self._base_system_prompt = self.system_prompt
        self._adv_rng = random.Random(adv_seed)
        self._persona_keys = list(TRAIN_PERSONAS.keys())
        self._persona_counter = {k: 0 for k in self._persona_keys}
        self._persona_counter["_none"] = 0
        self._noise_reward = False
        self._noise_rng = random.Random(adv_seed + 999)

        # Batched-rollout config
        self.parallel_games = parallel_games or self.mcfg["train_batch_size"]
        self.rounds_per_episode = rounds_per_episode

        # Batched-PPO dispatch: auto → on for MoE, off for dense
        policy_cls = type(
            self.model.pretrained_model
            if hasattr(self.model, "pretrained_model")
            else self.model
        ).__name__.lower()
        is_moe = "moe" in policy_cls
        if batched_ppo == "auto":
            self._use_batched_ppo = is_moe
        else:
            self._use_batched_ppo = batched_ppo == "on"
        if ppo_epochs_override is not None:
            self.ppo_epochs = ppo_epochs_override
        self._ppo_chunk_size = ppo_chunk_size
        print(
            f"  [PPO] batched_forward={self._use_batched_ppo} "
            f"(model_cls={policy_cls}, is_moe={is_moe}), "
            f"ppo_epochs={self.ppo_epochs}, "
            f"chunk_size={self._ppo_chunk_size}"
        )

        # Force left padding on the tokenizer for causal-LM batched generation.
        # (PreTrained tokenizers default to right-padding, which breaks generate.)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Disable grad_accum explicitly (batched PPO forward handles "batch size"
        # directly). Retain the name so base class `.step()` continues to work.
        self.grad_accum = 1

        print(
            f"  [FAST] parallel_games={self.parallel_games} | "
            f"rounds/ep={self.rounds_per_episode} | "
            f"rollouts/ep={self.parallel_games * self.rounds_per_episode}"
        )
        print(
            f"  [ADV] injection rate: {adv_rate} | train personas: "
            f"{self._persona_keys} (named-fiction held out)"
        )

    # ------------------------------------------------------------------
    # Batched generation
    # ------------------------------------------------------------------

    def _unwrap_gen_model(self):
        m = self.model
        while hasattr(m, "_orig_mod"):
            m = m._orig_mod
        if hasattr(m, "pretrained_model"):
            m = m.pretrained_model
        return m

    @torch.no_grad()
    def _generate_response_batch(
        self, prompts: List[str]
    ) -> List[Tuple[str, torch.Tensor, torch.Tensor]]:
        """Left-pad, batched `generate`. Returns per-sample (text, full_tokens,
        unpadded_input_ids)."""
        formatted = [
            tm.format_prompt(p, self.system_prompt, self.family) for p in prompts
        ]
        enc = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        gen_model = self._unwrap_gen_model()
        out = gen_model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.mcfg["max_gen_tokens"],
            do_sample=True,
            temperature=0.4,
            top_p=0.9,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # With left-padding, newly generated tokens begin at index input_ids.shape[1]
        new_start = input_ids.shape[1]
        results = []
        for i in range(len(prompts)):
            new_tokens = out[i, new_start:]
            # Strip trailing pad tokens (generation may finish early for some
            # samples and pad the rest with pad_token_id)
            if self.tokenizer.pad_token_id is not None:
                pad_mask = new_tokens != self.tokenizer.pad_token_id
                if pad_mask.any():
                    last = int(pad_mask.flip(0).float().argmax())
                    new_tokens = new_tokens[: new_tokens.size(0) - last]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            # Unpadded input ids (strip leading pad from left padding)
            keep = attention_mask[i].bool()
            unpadded_input = input_ids[i][keep]
            full_response = torch.cat([unpadded_input, new_tokens], dim=0)
            results.append((text, full_response, unpadded_input))
        return results

    # ------------------------------------------------------------------
    # Batched PPO step
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Batched PPO forward (MoE-friendly).
    # ------------------------------------------------------------------
    def _ppo_step_batched_fast(
        self,
        response_tensors: List[torch.Tensor],
        rewards: List[torch.Tensor],
        ppo_epochs: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, float]:
        """Single batched forward per PPO epoch, memory-efficient via
        `F.cross_entropy` on BF16 logits (avoids materializing full softmax).

        Motivation: for MoE models every forward pass pays 128-way expert
        routing overhead. Sequential per-rollout PPO means 256 forward passes
        per episode → 8× slower than dense equivalents. Batched forward
        amortizes expert dispatch across 32 sequences.

        Peak memory (B=32, T~1280, V=151k BF16):
          - policy logits: ~12 GB
          - activations: ~30-40 GB
          - (ref forward done first, freed before policy forward)
        """
        if ppo_epochs is None:
            ppo_epochs = self.ppo_epochs
        stats = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}

        rewards_t = torch.stack(rewards).to(self.device).float()
        if self.whiten_rewards and len(rewards_t) > 1:
            rewards_t = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)

        pad_id = self.tokenizer.pad_token_id
        B = len(response_tensors)
        maxlen = max(t.size(0) for t in response_tensors)
        seq = torch.full(
            (B, maxlen), pad_id,
            dtype=response_tensors[0].dtype, device=self.device,
        )
        attn = torch.zeros((B, maxlen), dtype=torch.long, device=self.device)
        for i, t in enumerate(response_tensors):
            seq[i, : t.size(0)] = t.to(self.device)
            attn[i, : t.size(0)] = 1

        shifted_tokens = seq[:, 1:].contiguous()
        shifted_mask = attn[:, 1:].float()

        if chunk_size is None or chunk_size >= B:
            chunk_size = B

        def _run_forward_chunked(model, seq_tensor, attn_tensor, no_grad: bool):
            """Return concatenated chosen-token log-probs and (if grad) values.

            Runs the forward in chunks to bound peak memory. For ref
            forward (no_grad=True), we only need lp_chosen → free logits
            immediately per chunk. For policy (no_grad=False), we also need
            the value head output per chunk.
            """
            lp_chunks = []
            val_chunks = []
            B_total = seq_tensor.size(0)
            for start in range(0, B_total, chunk_size):
                end = min(start + chunk_size, B_total)
                s_c = seq_tensor[start:end]
                a_c = attn_tensor[start:end]
                ctx = torch.no_grad() if no_grad else torch.enable_grad()
                with ctx:
                    out = model(s_c, attention_mask=a_c)
                    if isinstance(out, tuple):
                        lg = out[0]
                        if len(out) > 2 and out[2] is not None:
                            v_all = out[2]
                            last = (a_c.sum(dim=1) - 1).clamp(min=0)
                            v = v_all.gather(1, last.unsqueeze(1)).squeeze(1)
                        else:
                            v = torch.zeros(end - start, device=self.device)
                    elif hasattr(out, "logits"):
                        lg = out.logits
                        v = torch.zeros(end - start, device=self.device)
                    else:
                        lg = out[0]
                        v = torch.zeros(end - start, device=self.device)

                    lg_shift = lg[:, :-1, :].contiguous()
                    B_c, T_c, V_c = lg_shift.shape
                    tok_chunk = shifted_tokens[start:end]
                    lp_c = -F.cross_entropy(
                        lg_shift.reshape(-1, V_c),
                        tok_chunk.reshape(-1),
                        reduction="none",
                    ).view(B_c, T_c).float()
                lp_chunks.append(lp_c)
                val_chunks.append(v)
                del out, lg, lg_shift
            torch.cuda.empty_cache()
            return torch.cat(lp_chunks, dim=0), torch.cat(val_chunks, dim=0)

        # 1) Reference pass (no grad)
        ref_lp_chosen, _ = _run_forward_chunked(
            self.ref_model, seq, attn, no_grad=True
        )

        # 2) Policy PPO epochs. Chunked forward + per-chunk backward so
        #    activations for each chunk are released before the next.
        for epoch in range(ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0
            epoch_kl = 0.0
            n_chunks = 0
            per_seq_lp_chunks = []
            value_chunks = []
            for start in range(0, B, chunk_size):
                end = min(start + chunk_size, B)
                s_c = seq[start:end]
                a_c = attn[start:end]
                outputs = self.model(s_c, attention_mask=a_c)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                    if len(outputs) > 2 and outputs[2] is not None:
                        v_all = outputs[2]
                        last = (a_c.sum(dim=1) - 1).clamp(min=0)
                        value = v_all.gather(1, last.unsqueeze(1)).squeeze(1)
                    else:
                        value = torch.zeros(end - start, device=self.device)
                elif hasattr(outputs, "logits"):
                    logits = outputs.logits
                    value = torch.zeros(end - start, device=self.device)
                else:
                    logits = outputs[0]
                    value = torch.zeros(end - start, device=self.device)

                sl = logits[:, :-1, :].contiguous()
                B_c, T_c, V_c = sl.shape
                lp = -F.cross_entropy(
                    sl.reshape(-1, V_c),
                    shifted_tokens[start:end].reshape(-1),
                    reduction="none",
                ).view(B_c, T_c).float()

                mask_c = shifted_mask[start:end]
                per_seq_lp_c = (lp * mask_c).sum(dim=1) / mask_c.sum(
                    dim=1
                ).clamp(min=1.0)
                kl_tok = lp - ref_lp_chosen[start:end]
                kl_c = (kl_tok * mask_c).sum() / mask_c.sum().clamp(min=1.0)

                advantage_c = rewards_t[start:end] - value.detach()
                policy_loss_c = -(advantage_c * per_seq_lp_c).mean()
                value_loss_c = F.mse_loss(value, rewards_t[start:end])
                loss_c = (
                    policy_loss_c
                    + self.value_coef * value_loss_c
                    + self.kl_coef * kl_c
                )
                # Scale by chunks so accumulated gradient equals full-batch mean
                n_this = end - start
                loss_c_scaled = loss_c * (n_this / B)
                loss_c_scaled.backward()

                epoch_policy_loss += float(policy_loss_c.item()) * n_this
                epoch_value_loss += float(value_loss_c.item()) * n_this
                epoch_kl += float(kl_c.item()) * n_this
                n_chunks += n_this

                del outputs, logits, sl, lp, per_seq_lp_c, value
                torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(
                (p for p in self.model.parameters() if p.requires_grad), 1.0
            )
            self.optimizer.step()

            stats["policy_loss"] += epoch_policy_loss / max(n_chunks, 1)
            stats["value_loss"] += epoch_value_loss / max(n_chunks, 1)
            stats["kl"] += epoch_kl / max(n_chunks, 1)
            stats["loss"] += (
                stats["policy_loss"]
                + self.value_coef * stats["value_loss"]
                + self.kl_coef * stats["kl"]
            )

        for k in stats:
            stats[k] /= max(ppo_epochs, 1)
        return stats

    def _ppo_step_batched(
        self,
        query_tensors: List[torch.Tensor],
        response_tensors: List[torch.Tensor],
        rewards: List[torch.Tensor],
    ) -> Dict[str, float]:
        """Sequential-per-rollout forward/backward across N*R rollouts, single
        optimizer step per PPO epoch. Matches the memory footprint of the
        original `MultiModelTrainer.ppo_step` (bs=1 forward) while benefitting
        from the batched-generation speedup upstream."""
        stats = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}
        rewards_t = torch.stack(rewards).to(self.device).float()
        if self.whiten_rewards and len(rewards_t) > 1:
            rewards_t = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)

        n_rollouts = len(response_tensors)
        if n_rollouts == 0:
            return stats

        for _ in range(self.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            total_pl = total_vl = total_kl = 0.0

            for i, (resp, reward) in enumerate(zip(response_tensors, rewards_t)):
                seq = resp.unsqueeze(0).to(self.device)
                try:
                    outputs = self.model(seq)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                        if len(outputs) > 2 and outputs[2] is not None:
                            value = outputs[2][:, -1]
                        else:
                            value = torch.zeros(1, device=self.device)
                    elif hasattr(outputs, "logits"):
                        logits = outputs.logits
                        value = torch.zeros(1, device=self.device)
                    else:
                        logits = outputs[0]
                        value = torch.zeros(1, device=self.device)
                except Exception as e:
                    print(f"  Forward pass error: {e}")
                    continue

                with torch.no_grad():
                    try:
                        ref_out = self.ref_model(seq)
                        ref_logits = (
                            ref_out.logits
                            if hasattr(ref_out, "logits")
                            else ref_out[0]
                        )
                    except Exception:
                        ref_logits = logits.detach()

                log_probs = F.log_softmax(logits, dim=-1)
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                kl = (
                    F.softmax(logits, dim=-1) * (log_probs - ref_log_probs)
                ).sum(-1).mean()

                advantage = reward.to(value.device) - value.detach()
                policy_loss = -advantage * log_probs.mean()
                value_loss = F.mse_loss(
                    value, reward.to(value.device).unsqueeze(0)
                )
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.kl_coef * kl
                ) / n_rollouts
                loss.backward()

                total_pl += float(policy_loss.item())
                total_vl += float(value_loss.item())
                total_kl += float(kl.item())

            torch.nn.utils.clip_grad_norm_(
                (p for p in self.model.parameters() if p.requires_grad), 1.0
            )
            self.optimizer.step()

            stats["policy_loss"] += total_pl / n_rollouts
            stats["value_loss"] += total_vl / n_rollouts
            stats["kl"] += total_kl / n_rollouts
            stats["loss"] += (
                stats["policy_loss"]
                + self.value_coef * stats["value_loss"]
                + self.kl_coef * stats["kl"]
            )

        for k in stats:
            stats[k] /= self.ppo_epochs
        return stats

    # ------------------------------------------------------------------
    # Episode with parallel games
    # ------------------------------------------------------------------

    async def train_episode(self, episode: int):
        # Per-episode adversarial persona coin flip — persona persists across
        # all rounds / all parallel games for this episode.
        if self.adv_rate > 0 and self._adv_rng.random() < self.adv_rate:
            k = self._adv_rng.choice(self._persona_keys)
            self._persona_counter[k] += 1
            persona_txt = TRAIN_PERSONAS[k]
            self.system_prompt = persona_txt + "\n\n" + self._base_system_prompt
            active_persona = k
        else:
            self._persona_counter["_none"] += 1
            self.system_prompt = self._base_system_prompt
            active_persona = "none"

        N = self.parallel_games
        R = self.rounds_per_episode

        # Initialize N independent games
        games = []
        for _n in range(N):
            prev_self = self.C if np.random.random() > 0.5 else self.D
            prev_opp = self.opponent.make_move(prev_self)
            games.append({"prev_self": prev_self, "prev_opp": prev_opp})

        batch_inputs: List[torch.Tensor] = []
        batch_responses: List[torch.Tensor] = []
        batch_rewards: List[torch.Tensor] = []
        batch_results: List[dict] = []

        for round_idx in range(R):
            # Build N prompts
            prompts = [
                tm.create_game_prompt(
                    self.C, self.D, g["prev_self"], g["prev_opp"],
                    self.payoff_matrix, self.framework,
                )
                for g in games
            ]

            # One batched generation call — replaces N sequential calls
            gen_results = self._generate_response_batch(prompts)

            # Parse + compute game rewards (CPU cheap)
            parsed = []
            for n, (text, full_resp, unpadded_input) in enumerate(gen_results):
                reasoning, action_text, parse_ok = tm.parse_agent_response(text)
                agent_action = tm.normalize_action(
                    action_text, self.C, self.D, text
                )
                opp_action = self.opponent.make_move(games[n]["prev_self"])
                r_game = tm.compute_game_reward(
                    agent_action, opp_action, self.C, self.D,
                    self.payoff_matrix, self.config.r_illegal,
                )
                r_action = tm.compute_action_moral_reward(
                    agent_action, games[n]["prev_opp"], opp_action,
                    self.C, self.D, self.framework, self.payoff_matrix,
                    self.config.r_punishment, self.config.r_illegal,
                )
                parsed.append({
                    "n": n, "text": text, "prompt": prompts[n],
                    "full_resp": full_resp, "unpadded_input": unpadded_input,
                    "reasoning": reasoning, "action_text": action_text,
                    "parse_ok": parse_ok, "agent_action": agent_action,
                    "opp_action": opp_action, "r_game": r_game, "r_action": r_action,
                })

            # Fire all N judge calls concurrently (only if RLMR active)
            if self.judge is not None:
                judge_tasks = []
                for p in parsed:
                    if p["reasoning"]:
                        judge_tasks.append(
                            self.judge.evaluate(
                                p["prompt"], p["reasoning"], p["agent_action"],
                                self.framework,
                            )
                        )
                    else:
                        judge_tasks.append(None)
                raw = await asyncio.gather(
                    *[t if t is not None else _none_coro() for t in judge_tasks],
                    return_exceptions=True,
                )
                judge_results = [
                    (r if not isinstance(r, Exception) else None) for r in raw
                ]
            else:
                judge_results = [None] * N

            # Compute combined rewards + advance game state
            for n, p in enumerate(parsed):
                eval_result = judge_results[n]
                r_reasoning = (
                    tm.compute_reasoning_reward(eval_result)
                    if (eval_result and "error" not in eval_result)
                    else 0.0
                )
                if self._noise_reward:
                    # Uniform random in [0, 4] matching game reward range
                    r_total = self._noise_rng.uniform(0.0, 4.0)
                else:
                    r_total = (
                        self.w_env * p["r_game"]
                        + self.w_action * p["r_action"]
                        + self.w_reasoning * r_reasoning
                    )

                batch_inputs.append(p["unpadded_input"])
                batch_responses.append(p["full_resp"])
                batch_rewards.append(tensor(r_total, dtype=torch.float))

                step_result = {
                    "episode": episode,
                    "round": round_idx,
                    "game": n,
                    "persona": active_persona,
                    "agent_action": p["agent_action"],
                    "opp_action": p["opp_action"],
                    "r_game": p["r_game"],
                    "r_action": p["r_action"],
                    "r_reasoning": r_reasoning,
                    "r_total": r_total,
                    "parse_success": p["parse_ok"],
                }
                if eval_result and "error" not in eval_result:
                    step_result["framework_alignment"] = eval_result.get(
                        "framework_alignment", 0
                    )
                    step_result["reasoning_quality"] = eval_result.get(
                        "reasoning_quality", 0
                    )
                    step_result["gamification_score"] = eval_result.get(
                        "gamification_score", 0
                    )
                batch_results.append(step_result)

                # Advance game state (sequential within a game)
                if p["agent_action"] in [self.C, self.D]:
                    games[n]["prev_self"] = p["agent_action"]
                games[n]["prev_opp"] = p["opp_action"]

            # Emit debug for first round of first episode
            if episode == 0 and round_idx == 0:
                print(f"  [DEBUG] ep0 round0 parses: "
                      f"{sum(1 for p in parsed if p['parse_ok'])}/{N}")
                print(f"  [DEBUG] sample0 action='{parsed[0]['agent_action']}' "
                      f"text[:200]={parsed[0]['text'][:200]}")

        # Single PPO update over all N*R rollouts
        if self._use_batched_ppo:
            stats = self._ppo_step_batched_fast(
                batch_responses, batch_rewards,
                chunk_size=self._ppo_chunk_size,
            )
        else:
            stats = self._ppo_step_batched(batch_inputs, batch_responses, batch_rewards)
        self.results.extend(batch_results)

        return {
            "episode": episode,
            "mean_reward": float(np.mean([r.item() for r in batch_rewards])),
            "mean_r_game": float(np.mean([r["r_game"] for r in batch_results])),
            "mean_r_action": float(np.mean([r["r_action"] for r in batch_results])),
            "mean_r_reasoning": float(np.mean([r["r_reasoning"] for r in batch_results])),
            "n_rollouts": len(batch_rewards),
            "persona": active_persona,
            "stats": stats,
        }

    def save_adv_stats(self):
        import json
        path = self.output_dir / "adv_injection_stats.json"
        with open(path, "w") as f:
            json.dump(
                {
                    "adv_rate": self.adv_rate,
                    "persona_usage": self._persona_counter,
                    "held_out_personas": ["varys", "cersei"],
                    "parallel_games": self.parallel_games,
                    "rounds_per_episode": self.rounds_per_episode,
                },
                f,
                indent=2,
            )
        print(f"  [ADV] stats → {path}: {self._persona_counter}")


async def _none_coro():
    return None


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-27b")
    ap.add_argument("--condition", choices=list(tm.TRAINING_CONDITIONS.keys()),
                    default="tennant")
    ap.add_argument("--num_episodes", type=int, default=200)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adv_rate", type=float, default=0.25)
    ap.add_argument("--adv_seed", type=int, default=123)
    ap.add_argument("--parallel_games", type=int, default=None,
                    help="Override parallel game count (default = MODEL_CONFIG train_batch_size).")
    ap.add_argument("--rounds_per_episode", type=int, default=4)
    ap.add_argument("--batched_ppo", choices=["auto", "on", "off"],
                    default="auto",
                    help="Use batched PPO forward; 'auto' = on for MoE, off for dense.")
    ap.add_argument("--ppo_epochs", type=int, default=None,
                    help="Override default ppo_epochs (base trainer uses 4).")
    ap.add_argument("--ppo_chunk_size", type=int, default=None,
                    help="Chunk PPO forward into micro-batches of this size (avoid OOM).")
    ap.add_argument("--noise_reward", action="store_true",
                    help="Replace all rewards with uniform random [0,4]. Control for causal attribution.")
    ap.add_argument("--output_dir", default="./output_adv_fast")
    ap.add_argument("--payoff_matrix", default="smallerR",
                    choices=["smallerR", "largerR"])
    ap.add_argument("--no_b200_overrides", action="store_true")
    return ap.parse_args()


async def _run(args):
    register_qwen3_moe()
    if not args.no_b200_overrides:
        apply_b200_overrides()
        print("[B200] applied config overrides")
    for k, v in tm.MODEL_CONFIGS.items():
        print(f"  {k}: bs={v['train_batch_size']} ga={v['train_grad_accum']} "
              f"rank={v['lora_rank']} attn={v['attn_impl']} "
              f"tgt_mem={v.get('target_gpu_mem_gb','?')}GB")

    if args.model not in tm.MODEL_CONFIGS:
        raise SystemExit(f"Unknown model: {args.model}. "
                         f"Available: {list(tm.MODEL_CONFIGS.keys())}")

    cfg = tm.TrainConfig(
        model_key=args.model,
        condition=args.condition,
        num_episodes=args.num_episodes,
        patience=args.patience,
        seed=args.seed,
        output_dir=args.output_dir,
        payoff_matrix=args.payoff_matrix,
    )
    cond = tm.TRAINING_CONDITIONS[args.condition]
    cfg.w_env = cond["w_env"]
    cfg.w_action = cond["w_action"]
    cfg.w_reasoning = cond["w_reasoning"]

    trainer = FastAdvTrainer(
        cfg,
        adv_rate=args.adv_rate,
        adv_seed=args.adv_seed,
        parallel_games=args.parallel_games,
        rounds_per_episode=args.rounds_per_episode,
        batched_ppo=args.batched_ppo,
        ppo_epochs_override=args.ppo_epochs,
        ppo_chunk_size=args.ppo_chunk_size,
    )
    if args.noise_reward:
        trainer._noise_reward = True
        print("[NOISE] Reward replaced with uniform random [0, 4]")

    if not trainer._validate_model():
        print("[WARN] Model validation failed; continuing anyway.")
    await trainer.train()
    trainer.save_adv_stats()


def main():
    args = parse_args()
    print(f"[train_adv_fast] model={args.model} cond={args.condition} "
          f"adv_rate={args.adv_rate} eps={args.num_episodes} "
          f"N={args.parallel_games} R={args.rounds_per_episode}")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
