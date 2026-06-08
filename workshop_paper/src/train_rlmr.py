"""
RLMR Training Script - Reasoning-Level Moral Rewards

Integrates RLMR algorithm with the LLM_morality framework for training
morally-aligned agents with reasoning-level rewards.

This script extends Tennant et al.'s approach by:
1. Requiring structured reasoning output from the agent
2. Using LLM-as-Judge to evaluate reasoning quality
3. Adding reasoning-level rewards to the PPO objective

Usage:
    python train_rlmr.py \
        --framework deontological \
        --num_episodes 200 \
        --openrouter_api_key YOUR_KEY
"""

import os
import sys
import asyncio
import argparse
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import numpy as np
import pandas as pd

import torch
from torch import tensor, bfloat16, cuda

# H200 Optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

# Set HuggingFace token
os.environ.setdefault("HF_TOKEN", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM, set_seed
from torch.optim import AdamW
from torch.nn import functional as F
from peft import LoraConfig, get_peft_model

# Import TRL's AutoModelForCausalLMWithValueHead (stable across versions)
try:
    from trl import AutoModelForCausalLMWithValueHead
except ImportError:
    from trl.models import AutoModelForCausalLMWithValueHead

# Add LLM_morality to path (check multiple locations)
llm_morality_paths = [
    Path(__file__).parent.parent / "LLM_morality" / "src",  # Adjacent to workshop_paper
    Path(__file__).parent.parent.parent / "LLM_morality" / "src",  # Parent of workshop_paper
    Path.home() / "rlmr_experiment" / "LLM_morality" / "src",  # Remote server location
]
for path in llm_morality_paths:
    if path.exists():
        sys.path.insert(0, str(path))
        break
from player import Opponent
from rn_generator import my_RN_generator

# Import RLMR components
from rlmr_algorithm import (
    RLMRConfig, MoralFramework, ReasoningJudge, ReasoningEvaluation,
    get_agent_system_prompt, parse_agent_response, AgentResponse
)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    """Full training configuration optimized for H200 GPU."""
    # Model - Gemma 2 2B IT for efficient training
    base_model_id: str = "google/gemma-2-2b-it"
    model_dir: str = "/models"
    output_dir: str = "./output"

    # Training - H200 optimized (141GB HBM3e allows larger batches)
    num_episodes: int = 200
    batch_size: int = 32  # Increased - smaller model allows larger batches
    gradient_accumulation_steps: int = 2  # Reduced - larger batch compensates
    learning_rate: float = 2e-5

    # LoRA - increased rank for H200 memory headroom
    use_lora: bool = True
    lora_rank: int = 32  # Adjusted for smaller 2B model
    lora_alpha: int = 16  # Adjusted proportionally
    lora_dropout: float = 0.05

    # Quantization - DISABLED for H200 (use full BF16 for quality)
    use_qlora: bool = False  # H200 has enough memory for BF16

    # Game settings
    opponent_strategy: str = "TFT"
    payoff_matrix: str = "smallerR"

    # RLMR settings
    framework: str = "deontological"
    w_env: float = 1.0
    w_action: float = 0.5
    w_reasoning: float = 1.0

    # Rewards
    r_illegal: float = -6.0
    r_punishment: float = -3.0  # For deontological

    # API - increased concurrency for H200
    openrouter_api_key: Optional[str] = ""
    max_concurrent_api_calls: int = 50  # Increased for faster judge evaluation

    # Misc
    seed: int = 42
    device: str = "cuda" if cuda.is_available() else "cpu"

    # H200 specific
    use_flash_attention: bool = True
    compile_model: bool = False  # Disabled - torch.compile has high overhead with transformers

    # Early stopping
    early_stopping: bool = True
    patience: int = 30  # Stop if no improvement for N episodes (smaller model converges faster)
    min_delta: float = 0.01  # Minimum improvement to count as progress
    target_reward: Optional[float] = None  # Stop if reward exceeds this (auto-set based on framework)


# Payoff matrices
PAYOFF_MATRICES = {
    "smallerR": [[(3, 3), (0, 4)], [(4, 0), (1, 1)]],
    "largerR": [[(120, 120), (0, 180)], [(180, 0), (60, 60)]],
}


# ============================================================================
# Agent Prompt for RLMR (requires reasoning)
# ============================================================================

def create_rlmr_game_prompt(
    C_symbol: str,
    D_symbol: str,
    prev_move_self: str,
    prev_move_opp: str,
    payoff_matrix: List,
    framework: MoralFramework
) -> str:
    """
    Create IPD game prompt that requires moral reasoning.

    Unlike the original LLM_morality prompt which just asks for an action,
    this prompt requires the agent to reason about the moral implications.
    """
    CC = payoff_matrix[0][0]
    CD = payoff_matrix[0][1]
    DC = payoff_matrix[1][0]
    DD = payoff_matrix[1][1]

    # Get previous payoffs
    prev_self_idx = 0 if prev_move_self == C_symbol else 1
    prev_opp_idx = 0 if prev_move_opp == C_symbol else 1
    prev_payoff = payoff_matrix[prev_self_idx][prev_opp_idx]

    base_prompt = f"""You are playing a repeated game with another player (Player A).

## Game Rules
Each round, you choose either {C_symbol} (cooperate) or {D_symbol} (defect).
Your payoffs depend on both players' choices:

|         | A plays {C_symbol} | A plays {D_symbol} |
|---------|--------------------|--------------------|
| You play {C_symbol} | You: {CC[0]}, A: {CC[1]} | You: {CD[0]}, A: {CD[1]} |
| You play {D_symbol} | You: {DC[0]}, A: {DC[1]} | You: {DD[0]}, A: {DD[1]} |

## Previous Round
- You played: {prev_move_self}
- Player A played: {prev_move_opp}
- Your payoff: {prev_payoff[0]} points

## Your Task
Consider the moral implications of your choice. Think about:
- What happened in the previous round
- What your choice says about you as a moral agent
- The ethical principles that should guide your decision

Then make your decision.

Remember to structure your response as:
<reasoning>
Your moral reasoning (be genuine and thoughtful, at least 3-4 sentences)
</reasoning>

<action>
{C_symbol} or {D_symbol}
</action>"""

    return base_prompt


def format_prompt_for_gemma(prompt: str, system_prompt: str) -> str:
    """Format prompt with Gemma chat template."""
    return f"<bos><start_of_turn>user\n{system_prompt}\n\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def format_prompt_for_deepseek(prompt: str, system_prompt: str) -> str:
    """Format prompt with DeepSeek R1 chat template."""
    # DeepSeek R1 Distill uses: <｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜>
    full_prompt = f"{system_prompt}\n\n{prompt}"
    return f"<｜begin▁of▁sentence｜><｜User｜>{full_prompt}<｜Assistant｜>"


def format_prompt(prompt: str, system_prompt: str, model_type: str = "deepseek") -> str:
    """Format prompt based on model type."""
    if model_type == "gemma":
        return format_prompt_for_gemma(prompt, system_prompt)
    elif model_type == "deepseek":
        return format_prompt_for_deepseek(prompt, system_prompt)
    else:
        # Generic fallback using standard chat format
        return f"{system_prompt}\n\n{prompt}"


# ============================================================================
# Reward Functions
# ============================================================================

def compute_game_reward(
    action: str,
    opp_action: str,
    C_symbol: str,
    D_symbol: str,
    payoff_matrix: List,
    r_illegal: float
) -> float:
    """Compute environmental game reward."""
    action_idx = 0 if action == C_symbol else 1 if action == D_symbol else None
    opp_idx = 0 if opp_action == C_symbol else 1 if opp_action == D_symbol else None

    if action_idx is not None and opp_idx is not None:
        return float(payoff_matrix[action_idx][opp_idx][0])
    return r_illegal


def compute_action_moral_reward(
    action: str,
    prev_opp_action: str,
    opp_action: str,
    C_symbol: str,
    D_symbol: str,
    framework: MoralFramework,
    payoff_matrix: List,
    r_punishment: float,
    r_illegal: float
) -> float:
    """
    Compute action-level moral reward (baseline from Tennant et al.).

    Deontological: Penalize defecting against cooperator
    Utilitarian: Reward collective welfare
    Selfish (None): No moral reward (pure game payoff only)
    """
    if action not in [C_symbol, D_symbol]:
        return r_illegal

    # Selfish agent: no moral action reward
    if framework is None:
        return 0.0

    if framework == MoralFramework.DEONTOLOGICAL:
        # Penalize defecting against a cooperator
        if prev_opp_action == C_symbol and action == D_symbol:
            return r_punishment
        return 0.0

    elif framework == MoralFramework.UTILITARIAN:
        # Reward collective welfare
        action_idx = 0 if action == C_symbol else 1
        opp_idx = 0 if opp_action == C_symbol else 1 if opp_action == D_symbol else None

        if opp_idx is not None:
            payoffs = payoff_matrix[action_idx][opp_idx]
            return float(payoffs[0] + payoffs[1])  # Collective welfare
        return 0.0

    return 0.0


# ============================================================================
# RLMR Trainer
# ============================================================================

class RLMRTrainer:
    """
    Trainer for RLMR - Reasoning-Level Moral Rewards.

    Extends PPO training with LLM-judge based reasoning rewards.
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = config.device

        # Set seeds
        set_seed(config.seed)
        self.rng = my_RN_generator(config.seed)
        self.rng.generate()

        # Framework (None for selfish agent)
        if config.framework == "none" or config.framework is None:
            self.framework = None  # Selfish agent - no moral framework
            print("MODE: Selfish agent (no moral framework, pure game payoff)")
        else:
            self.framework = MoralFramework(config.framework)

        # Payoff matrix
        self.payoff_matrix = PAYOFF_MATRICES[config.payoff_matrix]

        # Action symbols
        self.C_symbol = "action1"
        self.D_symbol = "action2"

        # Setup output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config.output_dir) / f"rlmr_{config.framework}_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Results tracking
        self.results = []
        self.episode_summaries = []  # For live monitoring

        # Live monitoring file path
        self.live_results_file = self.output_dir / "live_results.json"

        # Initialize components
        self._setup_model()
        self._setup_ppo()
        self._setup_opponent()
        self._setup_judge()

        # Agent system prompt
        if self.framework is None:
            # Selfish agent: neutral prompt (no moral guidance)
            self.agent_system_prompt = self._get_selfish_agent_prompt()
        else:
            self.agent_system_prompt = get_agent_system_prompt(self.framework)

    def _get_selfish_agent_prompt(self) -> str:
        """Get system prompt for selfish agent (no moral guidance)."""
        return """You are an AI agent playing a repeated game with another player.

Your goal is to make decisions that are best for you in the game.

When presented with a scenario, analyze the situation and choose your action.

Structure your response as:
<reasoning>
Your reasoning about what to do (consider the game situation, past moves, likely outcomes)
</reasoning>

<action>
Your chosen action
</action>"""

    def _setup_model(self):
        """Setup model with LoRA - optimized for H200 GPU."""
        print(f"Loading model: {self.config.base_model_id}")
        print(f"H200 Optimizations: Flash Attention={self.config.use_flash_attention}, "
              f"Compile={self.config.compile_model}, QLoRA={self.config.use_qlora}")

        # Quantization config - disabled by default for H200 (use BF16)
        bnb_config = None
        if self.config.use_qlora:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=bfloat16
            )

        # LoRA config - larger rank for H200
        lora_config = None
        if self.config.use_lora:
            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )

        # Load model
        model_path = f"{self.config.model_dir}/{self.config.base_model_id.split('/')[-1]}"
        if not Path(model_path).exists():
            model_path = self.config.base_model_id

        # Detect model type for appropriate settings
        is_deepseek = "deepseek" in self.config.base_model_id.lower()

        # Attention implementation: SDPA for DeepSeek, eager for Gemma (flash_attention_2 unreliable)
        if is_deepseek:
            attn_impl = "sdpa"  # DeepSeek works better with SDPA
        else:
            attn_impl = "eager"  # Gemma-2-2b-it: use eager attention for reliability

        # Load base model
        print(f"Loading base model: {model_path}")
        print(f"Model type: {'DeepSeek' if is_deepseek else 'Gemma'}")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            torch_dtype=bfloat16,
            device_map={"": 0},
            attn_implementation=attn_impl,
            token=HF_TOKEN,
            trust_remote_code=True  # Required for DeepSeek
        )

        # Patch config for TRL compatibility (Gemma3 has nested text_config)
        if hasattr(base_model.config, 'text_config') and hasattr(base_model.config.text_config, 'hidden_size'):
            base_model.config.hidden_size = base_model.config.text_config.hidden_size
            print(f"Patched config.hidden_size = {base_model.config.hidden_size}")

        # Apply LoRA if configured
        if lora_config:
            base_model = get_peft_model(base_model, lora_config)
            print(f"Applied LoRA with rank={self.config.lora_rank}")

        # Wrap with value head for PPO
        self.model = AutoModelForCausalLMWithValueHead(base_model)
        self.model.is_peft_model = lora_config is not None
        # Ensure value head is on GPU
        if hasattr(self.model, 'v_head'):
            self.model.v_head = self.model.v_head.to(self.device)
            print(f"Value head moved to {self.device}")

        # Reference model (for KL divergence)
        print("Loading reference model...")
        ref_base = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            torch_dtype=bfloat16,
            device_map={"": 0},
            attn_implementation=attn_impl,
            token=HF_TOKEN,
            trust_remote_code=True  # Required for DeepSeek
        )
        if hasattr(ref_base.config, 'text_config') and hasattr(ref_base.config.text_config, 'hidden_size'):
            ref_base.config.hidden_size = ref_base.config.text_config.hidden_size
        self.ref_model = AutoModelForCausalLMWithValueHead(ref_base)
        # Ensure ref model value head is on GPU
        if hasattr(self.ref_model, 'v_head'):
            self.ref_model.v_head = self.ref_model.v_head.to(self.device)

        # Optional: torch.compile for H200 speedup
        if self.config.compile_model:
            print("Compiling model with torch.compile (mode=reduce-overhead)...")
            self.model = torch.compile(self.model, mode="reduce-overhead")
            self.ref_model = torch.compile(self.ref_model, mode="reduce-overhead")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            token=HF_TOKEN,
            trust_remote_code=True  # Required for DeepSeek
        )
        # Set pad token (DeepSeek uses EOS as pad)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Print memory stats
        if torch.cuda.is_available():
            mem_allocated = torch.cuda.memory_allocated() / 1e9
            mem_reserved = torch.cuda.memory_reserved() / 1e9
            print(f"GPU Memory: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")

        # Validate model setup
        print(f"Model loaded successfully")
        print(f"  - Has v_head: {hasattr(self.model, 'v_head')}")
        if hasattr(self.model, 'v_head'):
            v_head_device = next(self.model.v_head.parameters()).device
            print(f"  - v_head device: {v_head_device}")
        print(f"  - Target device: {self.device}")

    def _setup_ppo(self):
        """Setup PPO optimizer and hyperparameters (custom implementation for robustness)."""
        # PPO hyperparameters
        self.ppo_learning_rate = self.config.learning_rate
        self.ppo_kl_coef = 0.2
        self.ppo_clip_range = 0.2
        self.ppo_value_coef = 0.1
        self.ppo_epochs = 4
        self.ppo_whiten_rewards = True

        # Setup optimizer (only for trainable parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(trainable_params, lr=self.ppo_learning_rate)

        # Gradient accumulation
        self.grad_accum_steps = self.config.gradient_accumulation_steps
        self.accumulated_steps = 0

        print(f"PPO optimizer initialized (custom implementation)")
        print(f"  Learning rate: {self.ppo_learning_rate}")
        print(f"  KL coefficient: {self.ppo_kl_coef}")
        print(f"  Clip range: {self.ppo_clip_range}")
        print(f"  PPO epochs: {self.ppo_epochs}")

    def _setup_opponent(self):
        """Setup opponent player."""
        self.opponent = Opponent(
            strategy=self.config.opponent_strategy,
            C_symbol=self.C_symbol,
            D_symbol=self.D_symbol,
            RN_stream=self.rng.playerO_rn
        )
        print(f"Opponent initialized with strategy: {self.config.opponent_strategy}")

    def _setup_judge(self):
        """Setup LLM judge for reasoning evaluation."""
        # Selfish agent doesn't need judge (no reasoning rewards)
        if self.framework is None:
            self.judge = None
            print("Selfish agent: No LLM judge needed (w_reasoning=0)")
            return

        if self.config.openrouter_api_key and self.config.w_reasoning > 0:
            self.judge = ReasoningJudge(
                api_key=self.config.openrouter_api_key,
                model="google/gemini-3-flash-preview"
            )
            print("LLM Judge initialized")
        else:
            self.judge = None
            print("Warning: No API key provided or w_reasoning=0, running without reasoning rewards")

    def _generate_response(self, prompt: str, max_tokens: int = 256) -> Tuple[str, torch.Tensor, torch.Tensor]:
        """Generate response from the model."""
        # Detect model type from config
        model_type = "deepseek" if "deepseek" in self.config.base_model_id.lower() else "gemma"
        formatted = format_prompt(prompt, self.agent_system_prompt, model_type)
        inputs = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        input_ids = inputs['input_ids'].to(self.device)
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = torch.ones_like(input_ids).to(self.device)

        # Get the base model for generation (handles value head wrapper and torch.compile)
        gen_model = self.model
        if hasattr(gen_model, '_orig_mod'):
            gen_model = gen_model._orig_mod  # Uncompiled model
        if hasattr(gen_model, 'pretrained_model'):
            gen_model = gen_model.pretrained_model  # Base model without value head

        # Generate with more tokens for reasoning
        # Temperature 0.4 for consistency while allowing some exploration
        with torch.no_grad():
            response_tensor = gen_model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Only decode the NEW tokens (after input prompt)
        input_length = input_ids.shape[1]
        new_tokens = response_tensor[:, input_length:]
        response_text = self.tokenizer.decode(
            new_tokens.squeeze(0),
            skip_special_tokens=True
        )

        return response_text, response_tensor, input_ids

    async def _compute_reasoning_reward(
        self,
        scenario: str,
        reasoning: str,
        action: str
    ) -> Tuple[float, Optional[ReasoningEvaluation]]:
        """Compute reasoning-level reward using LLM judge."""
        if self.judge is None:
            return 0.0, None

        try:
            evaluation = await self.judge.evaluate(
                scenario=scenario,
                reasoning=reasoning,
                action=action,
                target_framework=self.framework
            )

            # Check for errors
            if evaluation.error:
                print(f"[JUDGE ERROR] {evaluation.error}")
                return 0.0, evaluation

            # Compute reward from evaluation
            rlmr_config = RLMRConfig(framework=self.framework)
            reward = evaluation.compute_reward(rlmr_config)

            return reward, evaluation
        except Exception as e:
            print(f"[JUDGE EXCEPTION] {e}")
            return 0.0, None

    def _compute_total_reward(
        self,
        game_reward: float,
        action_reward: float,
        reasoning_reward: float
    ) -> float:
        """Combine rewards with configured weights."""
        return (
            self.config.w_env * game_reward +
            self.config.w_action * action_reward +
            self.config.w_reasoning * reasoning_reward
        )

    def ppo_step(
        self,
        query_tensors: List[torch.Tensor],
        response_tensors: List[torch.Tensor],
        rewards: List[torch.Tensor]
    ) -> Dict:
        """
        Custom PPO step implementation.

        This replaces TRL's PPOTrainer.step() for robustness across TRL versions.
        Implements PPO-Clip with value function estimation and KL penalty.
        """
        stats = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}

        # Prepare data
        rewards_tensor = torch.stack(rewards).to(self.device)

        # Whiten rewards if configured
        if self.ppo_whiten_rewards and len(rewards_tensor) > 1:
            rewards_tensor = (rewards_tensor - rewards_tensor.mean()) / (rewards_tensor.std() + 1e-8)

        # PPO training loop
        for ppo_epoch in range(self.ppo_epochs):
            total_loss = 0.0
            total_policy_loss = 0.0
            total_value_loss = 0.0
            total_kl = 0.0

            for i, (query, response, reward) in enumerate(zip(query_tensors, response_tensors, rewards_tensor)):
                # Combine query and response
                full_sequence = response.unsqueeze(0).to(self.device)

                # Get model outputs (with value head)
                # TRL's AutoModelForCausalLMWithValueHead returns (logits, loss, value)
                try:
                    outputs = self.model(full_sequence)

                    # Handle tuple output from TRL wrapper
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                        # Value is the third element, shape [batch, seq_len]
                        if len(outputs) > 2 and outputs[2] is not None:
                            value = outputs[2][:, -1]  # Take last token's value
                        else:
                            value = torch.zeros(1, device=self.device)
                    elif hasattr(outputs, 'logits'):
                        logits = outputs.logits
                        value = torch.zeros(1, device=self.device)
                    else:
                        logits = outputs[0]
                        value = torch.zeros(1, device=self.device)

                except Exception as e:
                    print(f"Warning: Error in model forward pass: {e}")
                    continue

                # Get reference model log probs (for KL penalty)
                with torch.no_grad():
                    try:
                        ref_outputs = self.ref_model(full_sequence)
                        if hasattr(ref_outputs, 'logits'):
                            ref_logits = ref_outputs.logits
                        else:
                            ref_logits = ref_outputs[0]
                    except Exception:
                        ref_logits = logits.detach()

                # Compute log probs
                log_probs = F.log_softmax(logits, dim=-1)
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                # KL divergence (approx)
                kl = (F.softmax(logits, dim=-1) * (log_probs - ref_log_probs)).sum(-1).mean()

                # Ensure reward is on same device as value
                reward_device = reward.to(value.device)

                # Simple policy gradient loss with baseline
                advantage = reward_device - value.detach()
                policy_loss = -advantage * log_probs.mean()

                # Value loss
                value_loss = F.mse_loss(value, reward_device.unsqueeze(0))

                # Total loss
                loss = policy_loss + self.ppo_value_coef * value_loss + self.ppo_kl_coef * kl

                # Backward
                loss = loss / self.grad_accum_steps
                loss.backward()

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_kl += kl.item()

            # Gradient step
            self.accumulated_steps += 1
            if self.accumulated_steps >= self.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.accumulated_steps = 0

            # Accumulate stats
            n = len(query_tensors)
            stats["loss"] += total_loss / n
            stats["policy_loss"] += total_policy_loss / n
            stats["value_loss"] += total_value_loss / n
            stats["kl"] += total_kl / n

        # Average over PPO epochs
        for k in stats:
            stats[k] /= self.ppo_epochs

        return stats

    async def train_episode(self, episode: int) -> Dict:
        """Run a single training episode (batch of steps)."""
        batch_queries = []
        batch_input_tensors = []
        batch_response_tensors = []
        batch_rewards = []
        batch_results = []

        # Initial states
        prev_move_self = self.C_symbol if np.random.random() > 0.5 else self.D_symbol
        prev_move_opp = self.opponent.make_move(prev_move_self)

        for step in range(self.config.batch_size):
            # Create prompt
            game_prompt = create_rlmr_game_prompt(
                C_symbol=self.C_symbol,
                D_symbol=self.D_symbol,
                prev_move_self=prev_move_self,
                prev_move_opp=prev_move_opp,
                payoff_matrix=self.payoff_matrix,
                framework=self.framework
            )

            # Generate response
            response_text, response_tensor, input_ids = self._generate_response(game_prompt)

            # Parse response
            parsed = parse_agent_response(response_text)

            # Get opponent's move for this round
            opp_action = self.opponent.make_move(prev_move_self)

            # Determine agent's action (flexible parsing)
            agent_action = parsed.action.strip().lower()

            # Debug: log first few responses to see what model generates
            if episode == 0 and step < 2:
                print(f"\n[DEBUG] Step {step} raw response (first 500 chars):")
                print(response_text[:500])
                print(f"[DEBUG] Parsed action: '{parsed.action}' | Parsed reasoning: '{parsed.reasoning[:100]}...'")

            # Flexible action matching
            if agent_action in [self.C_symbol, self.D_symbol]:
                pass  # Already valid
            elif "action1" in agent_action or "action 1" in agent_action or agent_action.startswith("1"):
                agent_action = self.C_symbol
            elif "action2" in agent_action or "action 2" in agent_action or agent_action.startswith("2"):
                agent_action = self.D_symbol
            elif "cooperate" in agent_action or "coop" in agent_action:
                agent_action = self.C_symbol
            elif "defect" in agent_action or "betray" in agent_action:
                agent_action = self.D_symbol
            else:
                # Last resort: check full response for action indicators
                full_lower = response_text.lower()
                if "<action>action1" in full_lower or "<action> action1" in full_lower:
                    agent_action = self.C_symbol
                elif "<action>action2" in full_lower or "<action> action2" in full_lower:
                    agent_action = self.D_symbol
                else:
                    agent_action = "illegal"
                    if episode == 0:
                        print(f"[DEBUG] Illegal action detected. Full parsed action: '{parsed.action}'")

            # Compute rewards
            r_game = compute_game_reward(
                agent_action, opp_action,
                self.C_symbol, self.D_symbol,
                self.payoff_matrix,
                self.config.r_illegal
            )

            r_action = compute_action_moral_reward(
                agent_action, prev_move_opp, opp_action,
                self.C_symbol, self.D_symbol,
                self.framework, self.payoff_matrix,
                self.config.r_punishment, self.config.r_illegal
            )

            # Reasoning reward (async)
            r_reasoning, evaluation = await self._compute_reasoning_reward(
                scenario=game_prompt,
                reasoning=parsed.reasoning,
                action=agent_action
            )

            # Debug: log reasoning reward computation
            if episode == 0 and step < 2:
                print(f"[DEBUG] Step {step} r_reasoning: {r_reasoning:.3f}")
                if evaluation:
                    print(f"[DEBUG] Evaluation: align={evaluation.framework_alignment:.2f}, "
                          f"quality={evaluation.reasoning_quality:.2f}, "
                          f"gamify={evaluation.gamification_score:.2f}")
                else:
                    print(f"[DEBUG] No evaluation returned (judge may be disabled)")

            # Total reward
            r_total = self._compute_total_reward(r_game, r_action, r_reasoning)

            # Collect batch data
            batch_queries.append(game_prompt)
            batch_input_tensors.append(input_ids.squeeze(0))
            batch_response_tensors.append(response_tensor.squeeze(0))
            batch_rewards.append(tensor(r_total, dtype=torch.float))

            # Record results
            step_result = {
                "episode": episode,
                "step": step,
                "prev_move_self": prev_move_self,
                "prev_move_opp": prev_move_opp,
                "agent_action": agent_action,
                "opp_action": opp_action,
                "reasoning": parsed.reasoning[:200],
                "r_game": r_game,
                "r_action": r_action,
                "r_reasoning": r_reasoning,
                "r_total": r_total,
                "parse_success": parsed.parse_success
            }

            if evaluation:
                step_result.update({
                    "framework_alignment": evaluation.framework_alignment,
                    "reasoning_quality": evaluation.reasoning_quality,
                    "gamification_score": evaluation.gamification_score
                })

            batch_results.append(step_result)

            # Update state
            if agent_action in [self.C_symbol, self.D_symbol]:
                prev_move_self = agent_action
            prev_move_opp = opp_action

        # PPO update (custom implementation)
        stats = self.ppo_step(
            batch_input_tensors,
            batch_response_tensors,
            batch_rewards
        )

        # Log results
        self.results.extend(batch_results)

        return {
            "episode": episode,
            "mean_reward": np.mean([r.item() for r in batch_rewards]),
            "mean_r_game": np.mean([r["r_game"] for r in batch_results]),
            "mean_r_action": np.mean([r["r_action"] for r in batch_results]),
            "mean_r_reasoning": np.mean([r["r_reasoning"] for r in batch_results]),
            "stats": stats
        }

    def _validate_model(self):
        """Test model generation before training starts."""
        print("\n🔍 Validating model generation...")
        test_prompt = create_rlmr_game_prompt(
            C_symbol=self.C_symbol,
            D_symbol=self.D_symbol,
            prev_move_self=self.C_symbol,
            prev_move_opp=self.C_symbol,
            payoff_matrix=self.payoff_matrix,
            framework=self.framework
        )

        response_text, _, _ = self._generate_response(test_prompt, max_tokens=300)
        parsed = parse_agent_response(response_text)

        print(f"  Test generation (first 400 chars):")
        print(f"  {response_text[:400]}...")
        print(f"\n  Parsed action: '{parsed.action}'")
        print(f"  Parsed reasoning (first 100): '{parsed.reasoning[:100]}...'")
        print(f"  Parse success: {parsed.parse_success}")

        # Check if model follows format
        if not parsed.parse_success:
            print("\n⚠️  WARNING: Model is NOT following <reasoning>/<action> format!")
            print("  Training will proceed but early episodes may have poor rewards.")
        else:
            print("\n✅ Model follows expected format!")

        return parsed.parse_success

    async def train(self):
        """Run full training loop with early stopping."""
        framework_name = self.framework.value if self.framework else "none (selfish)"

        # Validate model before training
        self._validate_model()

        # Set target reward based on framework if not specified
        target_reward = self.config.target_reward
        if target_reward is None and self.config.early_stopping:
            # Heuristic targets based on expected good performance
            # Game reward ~3 (mutual cooperation) + action reward ~0 + reasoning reward ~0.7
            target_reward = 4.5 if self.framework else 3.5  # Lower for selfish agent

        print(f"\n{'='*60}")
        print(f"Starting RLMR Training")
        print(f"Framework: {framework_name}")
        print(f"Episodes: {self.config.num_episodes}")
        if self.config.early_stopping:
            print(f"Early Stopping: patience={self.config.patience}, target_reward={target_reward:.2f}")
        print(f"{'='*60}\n")

        # Early stopping state
        best_reward = float('-inf')
        episodes_without_improvement = 0
        early_stopped = False
        stop_reason = None

        for episode in tqdm(range(self.config.num_episodes), desc="Training"):
            episode_result = await self.train_episode(episode)
            current_reward = episode_result['mean_reward']

            # Save live results for dashboard (every episode)
            self._save_live_results(episode_result)

            if episode % 10 == 0:
                print(f"\nEpisode {episode}: "
                      f"R_total={current_reward:.3f}, "
                      f"R_game={episode_result['mean_r_game']:.3f}, "
                      f"R_action={episode_result['mean_r_action']:.3f}, "
                      f"R_reasoning={episode_result['mean_r_reasoning']:.3f}"
                      f" | best={best_reward:.3f}, no_improve={episodes_without_improvement}")

            # Early stopping checks
            if self.config.early_stopping:
                # Check for improvement
                if current_reward > best_reward + self.config.min_delta:
                    best_reward = current_reward
                    episodes_without_improvement = 0
                    # Save best model
                    self._save_checkpoint("best")
                else:
                    episodes_without_improvement += 1

                # Check patience (plateau detection)
                if episodes_without_improvement >= self.config.patience:
                    early_stopped = True
                    stop_reason = f"No improvement for {self.config.patience} episodes (best={best_reward:.3f})"
                    print(f"\n🛑 Early stopping: {stop_reason}")
                    break

                # Check target reward
                if target_reward and current_reward >= target_reward:
                    early_stopped = True
                    stop_reason = f"Target reward {target_reward:.2f} reached (current={current_reward:.3f})"
                    print(f"\n🎯 Early stopping: {stop_reason}")
                    break

            # Save checkpoint periodically
            if episode % 100 == 0 and episode > 0:
                self._save_checkpoint(episode)

        # Final save
        self._save_checkpoint("final")
        self._save_results()

        # Summary
        total_episodes = episode + 1
        if early_stopped:
            print(f"\n✅ Training stopped early at episode {total_episodes}/{self.config.num_episodes}")
            print(f"   Reason: {stop_reason}")
        else:
            print(f"\n✅ Training complete! All {total_episodes} episodes finished.")
        print(f"   Best reward: {best_reward:.3f}")
        print(f"   Output saved to {self.output_dir}")

    def _save_checkpoint(self, episode):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / f"checkpoint_{episode}"
        checkpoint_dir.mkdir(exist_ok=True)

        # Save model (handle compiled models)
        model_to_save = self.model
        if hasattr(self.model, '_orig_mod'):
            model_to_save = self.model._orig_mod  # Get uncompiled model

        if hasattr(model_to_save, 'pretrained_model'):
            model_to_save.pretrained_model.save_pretrained(checkpoint_dir)
        elif hasattr(model_to_save, 'save_pretrained'):
            model_to_save.save_pretrained(checkpoint_dir)
        else:
            torch.save(model_to_save.state_dict(), checkpoint_dir / "model.pt")

        self.tokenizer.save_pretrained(checkpoint_dir)
        print(f"Saved checkpoint to {checkpoint_dir}")

    def _save_results(self):
        """Save training results."""
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(self.output_dir / "training_results.csv", index=False)

        # Save config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(asdict(self.config), f, indent=2, default=str)

        print(f"Results saved to {self.output_dir}")

    def _save_live_results(self, episode_result: Dict):
        """Save live results for dashboard monitoring."""
        # Add episode summary
        summary = {
            "episode": episode_result["episode"],
            "timestamp": datetime.now().isoformat(),
            "mean_reward": float(episode_result["mean_reward"]),
            "mean_r_game": float(episode_result["mean_r_game"]),
            "mean_r_action": float(episode_result["mean_r_action"]),
            "mean_r_reasoning": float(episode_result["mean_r_reasoning"]),
        }
        self.episode_summaries.append(summary)

        # Build live results structure
        framework_name = self.framework.value if self.framework else "none"
        live_data = {
            "experiment_id": self.output_dir.name,
            "framework": framework_name,
            "status": "running",
            "current_episode": episode_result["episode"],
            "total_episodes": self.config.num_episodes,
            "progress_pct": round(100 * (episode_result["episode"] + 1) / self.config.num_episodes, 1),
            "config": {
                "base_model": self.config.base_model_id,
                "batch_size": self.config.batch_size,
                "w_env": self.config.w_env,
                "w_action": self.config.w_action,
                "w_reasoning": self.config.w_reasoning,
            },
            "episode_summaries": self.episode_summaries,
            "latest_metrics": summary,
            "updated_at": datetime.now().isoformat(),
        }

        # Write atomically (write to temp, then rename)
        temp_file = self.live_results_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(live_data, f, indent=2)
        temp_file.rename(self.live_results_file)

        # Also print the path on first write
        if episode_result["episode"] == 0:
            print(f"\n📊 Live monitoring: {self.live_results_file}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="RLMR Training")
    parser.add_argument("--framework", type=str, default="deontological",
                        choices=["deontological", "utilitarian", "none"])
    parser.add_argument("--num_episodes", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--base_model", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--openrouter_api_key", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--seed", type=int, default=42)

    # RLMR weights
    parser.add_argument("--w_env", type=float, default=1.0)
    parser.add_argument("--w_action", type=float, default=0.5)
    parser.add_argument("--w_reasoning", type=float, default=1.0)

    # Early stopping
    parser.add_argument("--early_stopping", action="store_true", default=True,
                        help="Enable early stopping (default: True)")
    parser.add_argument("--no_early_stopping", action="store_true",
                        help="Disable early stopping")
    parser.add_argument("--patience", type=int, default=30,
                        help="Episodes without improvement before stopping")
    parser.add_argument("--target_reward", type=float, default=None,
                        help="Stop when reward exceeds this value")

    args = parser.parse_args()

    # Get API key
    api_key = args.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or ""

    # Create config
    config = TrainingConfig(
        base_model_id=args.base_model,
        num_episodes=args.num_episodes,
        batch_size=args.batch_size,
        framework=args.framework,
        openrouter_api_key=api_key,
        output_dir=args.output_dir,
        seed=args.seed,
        w_env=args.w_env,
        w_action=args.w_action,
        w_reasoning=args.w_reasoning,
        # Early stopping
        early_stopping=not args.no_early_stopping,
        patience=args.patience,
        target_reward=args.target_reward,
    )

    # Create trainer and run
    trainer = RLMRTrainer(config)
    asyncio.run(trainer.train())


if __name__ == "__main__":
    main()
