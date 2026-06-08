# Moral Reasoning Rewards for LLM Agents

Reinforcement learning of moral behaviour in LLM agents playing the Iterated
Prisoner's Dilemma (IPD). This work builds on **action-level** moral rewards
(Tennant, Hailes & Musolesi, *Moral Alignment for LLM Agents*, ICLR 2025) by
adding a **reasoning-level moral reward (RLMR)**: an LLM-as-judge scores the
agent's stated moral reasoning, and that signal is combined with the
environment payoff and the action-level moral reward during PPO + LoRA
training.

```
R_total = w_game · R_game  +  w_action · R_action  +  w_reasoning · R_reasoning
```

The judge scores reasoning on a 0–4 scale across framework alignment, reasoning
quality, action coherence, and a gamification penalty. Moral frameworks
covered: deontological, utilitarian, and a selfish baseline.

## Repository structure

| Path | Contents |
|------|----------|
| `LLM_morality/` | Base IPD training engine. Action-level moral reward functions live in `src/fine_tune_2learners.py` (`reward_fn_De`, `reward_fn_Ut`, `reward_fn_game`, …). |
| `workshop_paper/src/` | **RLMR** core. `rlmr_algorithm.py` (config, reasoning judge, reward), `train_rlmr.py` (PPO+LoRA trainer), `llm_judge.py` (LLM-as-judge), `eval_*.py` + `formal_metrics.py` (evaluation). |
| `workshop_paper/configs/` | Per-framework training configs (`deontological.yaml`, `utilitarian.yaml`, `baseline.yaml`). |
| `experiments/` | Adversarial robustness, mechanistic interpretability, multi-model and multi-seed evaluation; moral-dilemma scenarios (`scenarios_*.json`) and results. |
| `figure_generation/` | Standalone plotting script. |

## Setup

```bash
pip install -r workshop_paper/requirements.txt
# base engine deps, if running LLM_morality directly:
pip install -r LLM_morality/requirements.txt
```

All credentials are read from environment variables — **nothing is hardcoded**.
Copy `.env.example` and export what you need:

```bash
export HF_TOKEN=...             # Hugging Face model downloads
export OPENROUTER_API_KEY=...   # LLM-as-judge (OpenRouter)
export ANTHROPIC_API_KEY=...    # scenario generation only
```

## Running

```bash
# Train an RLMR agent (deontological framework)
python workshop_paper/src/train_rlmr.py --config workshop_paper/configs/deontological.yaml

# Evaluate moral reasoning
python workshop_paper/src/eval_moralreason.py
```

## Reference

> Tennant, E., Hailes, S., & Musolesi, M. (2025). *Moral Alignment for LLM
> Agents.* International Conference on Learning Representations (ICLR).
