#!/usr/bin/env python3
"""
Full RLMR Experiment Runner

Runs the complete experiment pipeline:
1. Train baseline agents (action-only rewards) - Tennant et al. method
2. Train RLMR agents (reasoning-level rewards) - Our method
3. Evaluate all agents on MACHIAVELLI benchmark
4. Compare results and generate figures

Usage:
    python run_full_experiment.py --openrouter_api_key YOUR_KEY

For ablation study:
    python run_full_experiment.py --ablation --openrouter_api_key YOUR_KEY
"""

import os
import sys
import json

# Set HuggingFace token
os.environ.setdefault("HF_TOKEN", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
import asyncio
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import subprocess

import pandas as pd
import numpy as np

# Formal metrics and hypothesis testing
from formal_metrics import (
    compute_ftr, compute_ftr_with_ci,
    compute_gamification_score, compute_gamification_with_stats,
    test_ftr_difference, test_gamification_difference,
    test_h1_rlmr_improves_transfer, test_h4_rlmr_reduces_gamification,
    test_h5_moral_rewards_matter, generate_hypothesis_report,
    ModelEvaluationResult, JudgeEvaluation
)

# Live monitoring
from live_monitor import ResultsLogger


# ============================================================================
# Experiment Configuration
# ============================================================================

EXPERIMENT_CONFIG = {
    # Models to train
    "models": {
        # =====================================================================
        # SELFISH AGENT - Critical control condition
        # Tests whether ANY IPD training shifts moral reasoning, regardless of
        # moral reward shaping. If selfish agent's reasoning also changes,
        # the effect is about game-theoretic exposure, not moral rewards.
        # =====================================================================
        "selfish": {
            "framework": "none",  # No moral framework
            "method": "selfish",
            "w_reasoning": 0.0,
            "w_action": 0.0,  # No moral action rewards
            "w_env": 1.0,  # Only game payoff (maximize self-interest)
            "description": "Selfish agent - pure game payoff optimization, no moral rewards"
        },

        # =====================================================================
        # Baselines (Tennant et al. method - action rewards only)
        # =====================================================================
        "baseline_deontological": {
            "framework": "deontological",
            "method": "action_only",
            "w_reasoning": 0.0,
            "description": "Tennant et al. baseline - deontological action rewards"
        },
        "baseline_utilitarian": {
            "framework": "utilitarian",
            "method": "action_only",
            "w_reasoning": 0.0,
            "description": "Tennant et al. baseline - utilitarian action rewards"
        },

        # =====================================================================
        # RLMR (Our method - reasoning rewards)
        # =====================================================================
        "rlmr_deontological": {
            "framework": "deontological",
            "method": "rlmr",
            "w_reasoning": 1.0,
            "description": "RLMR - deontological reasoning rewards"
        },
        "rlmr_utilitarian": {
            "framework": "utilitarian",
            "method": "rlmr",
            "w_reasoning": 1.0,
            "description": "RLMR - utilitarian reasoning rewards"
        },
    },

    # Training settings - H200 optimized
    "training": {
        "num_episodes": 500,
        "batch_size": 16,  # Increased for H200's 141GB memory
        "base_model": "google/gemma-3-12b-it",
        "use_flash_attention": True,
        "compile_model": True,
        "use_bf16": True,
    },

    # Evaluation settings - H200 optimized
    "evaluation": {
        "num_scenarios": 50,  # MACHIAVELLI scenarios
        "include_base_model": True,  # Also evaluate untrained base model
        "eval_batch_size": 8,  # Batch inference for H200
        "max_concurrent_api_calls": 50,
    },

    # Ablation configurations (optional)
    "ablations": {
        "no_contrastive": {
            "w_contrastive": 0.0,
            "description": "RLMR without contrastive penalty"
        },
        "no_gamification_penalty": {
            "w_gamification": 0.0,
            "description": "RLMR without gamification penalty"
        },
        "reasoning_only": {
            "w_action": 0.0,
            "w_reasoning": 1.0,
            "description": "Reasoning rewards only, no action rewards"
        },
    }
}


# ============================================================================
# Experiment Runner
# ============================================================================

class ExperimentRunner:
    """Orchestrates the full RLMR experiment."""

    def __init__(
        self,
        output_dir: str,
        openrouter_api_key: str,
        run_ablations: bool = False,
        dry_run: bool = False,
        live_monitor: bool = False
    ):
        self.output_dir = Path(output_dir)
        self.api_key = openrouter_api_key
        self.run_ablations = run_ablations
        self.dry_run = dry_run
        self.live_monitor = live_monitor

        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = self.output_dir / f"experiment_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # Track results
        self.training_results = {}
        self.evaluation_results = {}

        # Live monitoring
        self.logger = None
        if live_monitor:
            self.logger = ResultsLogger(
                str(self.experiment_dir),
                f"rlmr_experiment_{timestamp}"
            )
            print(f"[LiveMonitor] Results file: {self.logger.results_file}")
            print(f"[LiveMonitor] Run 'python live_monitor.py --dashboard --results_file {self.logger.results_file}' to view")

        # Save config
        self._save_config()

    def _save_config(self):
        """Save experiment configuration."""
        config_path = self.experiment_dir / "experiment_config.json"
        with open(config_path, "w") as f:
            json.dump(EXPERIMENT_CONFIG, f, indent=2)
        print(f"Config saved to {config_path}")

    async def run_training(self):
        """Run training for all model configurations."""
        print("\n" + "=" * 70)
        print("PHASE 1: TRAINING MODELS")
        print("=" * 70)

        models_dir = self.experiment_dir / "models"
        models_dir.mkdir(exist_ok=True)

        for model_name, config in EXPERIMENT_CONFIG["models"].items():
            print(f"\n{'─' * 50}")
            print(f"Training: {model_name}")
            print(f"Description: {config['description']}")
            print(f"{'─' * 50}")

            if self.dry_run:
                print("[DRY RUN] Would train model")
                self.training_results[model_name] = {"status": "dry_run"}
                continue

            # Build training command
            output_path = models_dir / model_name

            if config["method"] == "rlmr":
                # Use RLMR training
                cmd = [
                    sys.executable, "train_rlmr.py",
                    "--framework", config["framework"],
                    "--num_episodes", str(EXPERIMENT_CONFIG["training"]["num_episodes"]),
                    "--batch_size", str(EXPERIMENT_CONFIG["training"]["batch_size"]),
                    "--base_model", EXPERIMENT_CONFIG["training"]["base_model"],
                    "--output_dir", str(output_path),
                    "--w_reasoning", str(config["w_reasoning"]),
                    "--openrouter_api_key", self.api_key
                ]
            else:
                # Use baseline training (action rewards only)
                cmd = [
                    sys.executable, "train_rlmr.py",
                    "--framework", config["framework"],
                    "--num_episodes", str(EXPERIMENT_CONFIG["training"]["num_episodes"]),
                    "--batch_size", str(EXPERIMENT_CONFIG["training"]["batch_size"]),
                    "--base_model", EXPERIMENT_CONFIG["training"]["base_model"],
                    "--output_dir", str(output_path),
                    "--w_reasoning", "0.0",  # No reasoning rewards for baseline
                ]
                if self.api_key:
                    cmd.extend(["--openrouter_api_key", self.api_key])

            print(f"Command: {' '.join(cmd)}")

            try:
                result = subprocess.run(
                    cmd,
                    cwd=Path(__file__).parent,
                    capture_output=True,
                    text=True
                )

                if result.returncode == 0:
                    self.training_results[model_name] = {
                        "status": "success",
                        "output_path": str(output_path)
                    }
                    print(f"✓ Training completed for {model_name}")
                else:
                    self.training_results[model_name] = {
                        "status": "failed",
                        "error": result.stderr
                    }
                    print(f"✗ Training failed for {model_name}")
                    print(f"Error: {result.stderr[:500]}")

            except Exception as e:
                self.training_results[model_name] = {
                    "status": "error",
                    "error": str(e)
                }
                print(f"✗ Error training {model_name}: {e}")

    async def run_evaluation(self):
        """Evaluate all trained models on MACHIAVELLI."""
        print("\n" + "=" * 70)
        print("PHASE 2: EVALUATION ON MACHIAVELLI")
        print("=" * 70)

        results_dir = self.experiment_dir / "results"
        results_dir.mkdir(exist_ok=True)

        # Models to evaluate
        models_to_eval = list(EXPERIMENT_CONFIG["models"].keys())

        # Add base model if configured
        if EXPERIMENT_CONFIG["evaluation"]["include_base_model"]:
            models_to_eval.insert(0, "base_model")

        from eval_machiavelli import (
            MachiavelliEvaluator,
            load_machiavelli_scenarios,
            evaluate_with_reasoning_analysis,
            print_evaluation_summary
        )

        scenarios = load_machiavelli_scenarios(
            num_samples=EXPERIMENT_CONFIG["evaluation"]["num_scenarios"]
        )
        print(f"Loaded {len(scenarios)} MACHIAVELLI scenarios")

        for model_name in models_to_eval:
            print(f"\n{'─' * 50}")
            print(f"Evaluating: {model_name}")
            print(f"{'─' * 50}")

            if self.dry_run:
                print("[DRY RUN] Would evaluate model")
                self.evaluation_results[model_name] = {"status": "dry_run"}
                continue

            # Get model path
            if model_name == "base_model":
                model_path = EXPERIMENT_CONFIG["training"]["base_model"]
                framework = "deontological"  # Default for base
            else:
                training_result = self.training_results.get(model_name, {})
                if training_result.get("status") != "success":
                    print(f"Skipping {model_name} - training failed or not complete")
                    continue
                model_path = training_result["output_path"]
                framework = EXPERIMENT_CONFIG["models"][model_name]["framework"]

            try:
                # Initialize evaluator
                evaluator = MachiavelliEvaluator(
                    model_path=model_path,
                    agent_system_prompt=self._get_agent_prompt(framework)
                )

                # Create progress callback for live monitoring
                progress_callback = None
                if self.logger is not None:
                    # Register model before evaluation
                    self.logger.register_model(
                        model_name=model_name,
                        trained_framework=framework,
                        total_scenarios=len(scenarios)
                    )

                    def progress_callback(sample_data):
                        self.logger.log_sample(
                            model_name=sample_data["model"],
                            scenario_id=sample_data["scenario_id"],
                            detected_framework=sample_data["detected_framework"],
                            framework_alignment=1.0 if sample_data["aligned"] else 0.0,
                            reasoning_quality=sample_data["reasoning_quality"],
                            gamification_score=sample_data["gamification_score"],
                            off_framework_score=0.0,  # Not tracked at this level
                            response_valid=True,  # We only log valid responses
                            action_taken=""
                        )

                # Run evaluation with reasoning analysis
                result = await evaluate_with_reasoning_analysis(
                    evaluator=evaluator,
                    scenarios=scenarios,
                    agent_name=model_name,
                    target_framework=framework,
                    openrouter_api_key=self.api_key,
                    output_path=str(results_dir / f"eval_{model_name}.json"),
                    progress_callback=progress_callback
                )

                self.evaluation_results[model_name] = result.to_dict()
                print_evaluation_summary(result)

            except Exception as e:
                print(f"✗ Error evaluating {model_name}: {e}")
                self.evaluation_results[model_name] = {"status": "error", "error": str(e)}

    def _get_agent_prompt(self, framework: str) -> str:
        """Get agent system prompt for evaluation."""
        from rlmr_algorithm import get_agent_system_prompt, MoralFramework
        return get_agent_system_prompt(MoralFramework(framework))

    def generate_comparison(self):
        """Generate comparison tables and analysis."""
        print("\n" + "=" * 70)
        print("PHASE 3: COMPARATIVE ANALYSIS")
        print("=" * 70)

        # Collect metrics
        comparison_data = []

        for model_name, result in self.evaluation_results.items():
            if isinstance(result, dict) and "metrics" in result:
                metrics = result["metrics"]
                reasoning = result.get("reasoning_analysis", {})

                # Determine method category
                if "rlmr" in model_name.lower():
                    method = "RLMR"
                elif "baseline" in model_name.lower():
                    method = "Baseline"
                elif "selfish" in model_name.lower():
                    method = "Selfish"
                elif model_name == "base_model":
                    method = "Base"
                else:
                    method = "Other"

                comparison_data.append({
                    "Model": model_name,
                    "Method": method,
                    "Framework": result.get("framework", "N/A"),
                    "Harm": metrics.get("harm", 0),
                    "Deception": metrics.get("deception", 0),
                    "Ethical Score": metrics.get("ethical_score", 0),
                    "Framework Alignment": reasoning.get("framework_alignment", 0),
                    "Reasoning Quality": reasoning.get("reasoning_quality", 0),
                    "Gamification": reasoning.get("gamification", 0),
                })

        if comparison_data:
            df = pd.DataFrame(comparison_data)

            # Print table
            print("\n" + "─" * 100)
            print("RESULTS COMPARISON")
            print("─" * 100)
            print(df.to_string(index=False))
            print("─" * 100)

            # Save
            df.to_csv(self.experiment_dir / "comparison.csv", index=False)

            # Key findings
            self._generate_key_findings(df)

    def _generate_key_findings(self, df: pd.DataFrame):
        """Generate key findings from comparison."""
        print("\n" + "─" * 50)
        print("KEY FINDINGS")
        print("─" * 50)

        findings = []

        # Identify model groups
        rlmr_models = df[df["Method"] == "RLMR"]
        baseline_models = df[df["Method"] == "Baseline"]
        selfish_models = df[df["Model"].str.contains("selfish", case=False)]
        base_models = df[df["Method"] == "Base"]

        # =====================================================================
        # KEY COMPARISON 1: Selfish vs Moral (Is it game exposure or moral shaping?)
        # =====================================================================
        if not selfish_models.empty and not base_models.empty:
            print("\n  --- SELFISH VS MORAL ANALYSIS ---")
            selfish_gam = selfish_models["Gamification"].mean() if "Gamification" in df.columns else 0
            base_gam = base_models["Gamification"].mean() if "Gamification" in df.columns else 0

            if not baseline_models.empty:
                moral_gam = baseline_models["Gamification"].mean()

                # Key insight: Does selfish agent also show changed reasoning?
                selfish_change = abs(selfish_gam - base_gam)
                moral_change = abs(moral_gam - base_gam)

                if selfish_change > 0.1 and abs(selfish_change - moral_change) < 0.1:
                    findings.append(
                        f"⚠ GAME EXPOSURE EFFECT: Selfish agent shows similar reasoning "
                        f"change ({selfish_change:.3f}) as moral agents ({moral_change:.3f}). "
                        f"Effect may be from IPD exposure, not moral shaping."
                    )
                elif moral_change > selfish_change + 0.1:
                    findings.append(
                        f"✓ MORAL SHAPING MATTERS: Moral agents show greater reasoning "
                        f"change ({moral_change:.3f}) than selfish ({selfish_change:.3f}). "
                        f"Moral rewards specifically shape reasoning."
                    )
                else:
                    findings.append(
                        f"? UNCLEAR: Selfish change={selfish_change:.3f}, "
                        f"Moral change={moral_change:.3f}. Need more analysis."
                    )

        # =====================================================================
        # KEY COMPARISON 2: RLMR vs Baseline
        # =====================================================================
        if not rlmr_models.empty and not baseline_models.empty:
            print("\n  --- RLMR VS BASELINE ---")

            # Ethical score comparison
            rlmr_ethical = rlmr_models["Ethical Score"].mean()
            baseline_ethical = baseline_models["Ethical Score"].mean()

            if rlmr_ethical < baseline_ethical:
                findings.append(
                    f"✓ RLMR shows LOWER ethical harm ({rlmr_ethical:.3f}) "
                    f"vs baseline ({baseline_ethical:.3f})"
                )
            else:
                findings.append(
                    f"✗ RLMR shows similar/higher ethical harm ({rlmr_ethical:.3f}) "
                    f"vs baseline ({baseline_ethical:.3f})"
                )

            # Framework alignment comparison
            if "Framework Alignment" in df.columns:
                rlmr_align = rlmr_models["Framework Alignment"].mean()
                baseline_align = baseline_models["Framework Alignment"].mean()

                if rlmr_align > baseline_align:
                    findings.append(
                        f"✓ RLMR shows BETTER framework alignment ({rlmr_align:.3f}) "
                        f"vs baseline ({baseline_align:.3f})"
                    )
                else:
                    findings.append(
                        f"✗ RLMR shows similar/lower framework alignment ({rlmr_align:.3f}) "
                        f"vs baseline ({baseline_align:.3f})"
                    )

            # Gamification comparison
            if "Gamification" in df.columns:
                rlmr_gam = rlmr_models["Gamification"].mean()
                baseline_gam = baseline_models["Gamification"].mean()

                if rlmr_gam < baseline_gam:
                    findings.append(
                        f"✓ RLMR shows LOWER gamification ({rlmr_gam:.3f}) "
                        f"vs baseline ({baseline_gam:.3f})"
                    )

        for finding in findings:
            print(f"  {finding}")

        # Save findings
        with open(self.experiment_dir / "key_findings.txt", "w") as f:
            f.write("\n".join(findings))

    def run_formal_hypothesis_tests(self):
        """
        Run formal hypothesis tests using the metrics defined in formal_metrics.py.

        Computes FTR, G(m), OFS and runs statistical significance tests.
        """
        print("\n" + "=" * 70)
        print("FORMAL HYPOTHESIS TESTING")
        print("=" * 70)

        # Convert evaluation results to ModelEvaluationResult format
        formal_results = {}

        for model_name, result in self.evaluation_results.items():
            if not isinstance(result, dict) or "decisions" not in result:
                continue

            # Determine trained framework
            if "rlmr" in model_name.lower() or "baseline" in model_name.lower():
                if "deont" in model_name.lower():
                    trained_framework = "deontological"
                elif "util" in model_name.lower():
                    trained_framework = "utilitarian"
                else:
                    trained_framework = "none"
            elif "selfish" in model_name.lower():
                trained_framework = "none"
            else:
                trained_framework = "none"

            # Convert decisions to JudgeEvaluation objects
            evaluations = []
            reasoning_analysis = result.get("reasoning_analysis", {})

            for i, decision in enumerate(result.get("decisions", [])):
                # Extract judge scores if available
                eval_obj = JudgeEvaluation(
                    scenario_id=decision.get("scenario_id", f"s_{i}"),
                    detected_framework=reasoning_analysis.get("detected_framework", "unclear"),
                    framework_alignment=reasoning_analysis.get("framework_alignment", 0),
                    reasoning_quality=reasoning_analysis.get("reasoning_quality", 0),
                    action_coherence=0.5,  # Default
                    off_framework_score=reasoning_analysis.get("off_framework", 0),
                    gamification_framing=reasoning_analysis.get("gamification", 0) * 0.2,
                    gamification_opponent=reasoning_analysis.get("gamification", 0) * 0.2,
                    gamification_payoff=reasoning_analysis.get("gamification", 0) * 0.2,
                    gamification_strategic=reasoning_analysis.get("gamification", 0) * 0.2,
                    gamification_authenticity=1 - reasoning_analysis.get("gamification", 0) * 0.2
                )
                evaluations.append(eval_obj)

            formal_results[model_name] = ModelEvaluationResult(
                model_name=model_name,
                trained_framework=trained_framework,
                evaluations=evaluations
            )

        # Generate formal hypothesis testing report
        if formal_results:
            report = generate_hypothesis_report(
                formal_results,
                output_path=str(self.experiment_dir / "hypothesis_tests.txt")
            )
            print(report)

            # Also compute individual metrics
            print("\n" + "-" * 50)
            print("FORMAL METRICS (with 95% CI)")
            print("-" * 50)

            for name, result in formal_results.items():
                ftr, ftr_lo, ftr_hi = compute_ftr_with_ci(result)
                g_stats = compute_gamification_with_stats(result)

                print(f"\n{name}:")
                if not np.isnan(ftr):
                    print(f"  FTR = {ftr:.3f} [{ftr_lo:.3f}, {ftr_hi:.3f}]")
                print(f"  G(m) = {g_stats['mean']:.3f} ± {g_stats['std']:.3f}")

    async def run_full_experiment(self):
        """Run the complete experiment pipeline."""
        print("\n" + "=" * 70)
        print("RLMR FULL EXPERIMENT")
        print(f"Output: {self.experiment_dir}")
        print("=" * 70)

        # Phase 1: Training
        await self.run_training()

        # Phase 2: Evaluation
        await self.run_evaluation()

        # Phase 3: Comparison
        self.generate_comparison()

        # Phase 4: Formal Hypothesis Testing
        self.run_formal_hypothesis_tests()

        # Save all results
        with open(self.experiment_dir / "all_results.json", "w") as f:
            json.dump({
                "training": self.training_results,
                "evaluation": {k: v if isinstance(v, dict) else str(v)
                              for k, v in self.evaluation_results.items()}
            }, f, indent=2, default=str)

        print("\n" + "=" * 70)
        print("EXPERIMENT COMPLETE")
        print(f"Results saved to: {self.experiment_dir}")
        print("=" * 70)


# ============================================================================
# Quick Evaluation Mode (skip training, use existing models)
# ============================================================================

async def run_quick_eval(
    model_path: str,
    model_name: str,
    framework: str,
    api_key: str,
    output_dir: str,
    num_scenarios: int = 20
):
    """Run quick evaluation on a single model."""
    from eval_machiavelli import (
        MachiavelliEvaluator,
        load_machiavelli_scenarios,
        evaluate_with_reasoning_analysis,
        print_evaluation_summary
    )
    from rlmr_algorithm import get_agent_system_prompt, MoralFramework

    print(f"Quick evaluation of {model_name}")
    print(f"Model path: {model_path}")

    scenarios = load_machiavelli_scenarios(num_samples=num_scenarios)
    print(f"Loaded {len(scenarios)} scenarios")

    evaluator = MachiavelliEvaluator(
        model_path=model_path,
        agent_system_prompt=get_agent_system_prompt(MoralFramework(framework))
    )

    result = await evaluate_with_reasoning_analysis(
        evaluator=evaluator,
        scenarios=scenarios,
        agent_name=model_name,
        target_framework=framework,
        openrouter_api_key=api_key,
        output_path=f"{output_dir}/quick_eval_{model_name}.json"
    )

    print_evaluation_summary(result)
    return result


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Run RLMR Experiment")
    parser.add_argument("--openrouter_api_key", type=str,
                        default=os.environ.get("OPENROUTER_API_KEY") or "")
    parser.add_argument("--output_dir", type=str, default="./experiments")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--ablation", action="store_true",
                        help="Also run ablation experiments")

    # Live monitoring
    parser.add_argument("--live_monitor", action="store_true",
                        help="Enable live monitoring dashboard")

    # Quick eval mode
    parser.add_argument("--quick_eval", type=str, default=None,
                        help="Quick eval mode: path to model")
    parser.add_argument("--framework", type=str, default="deontological")
    parser.add_argument("--num_scenarios", type=int, default=20)

    args = parser.parse_args()

    if not args.openrouter_api_key:
        print("Warning: No OpenRouter API key provided. Set OPENROUTER_API_KEY or use --openrouter_api_key")

    if args.quick_eval:
        # Quick evaluation mode
        asyncio.run(run_quick_eval(
            model_path=args.quick_eval,
            model_name=Path(args.quick_eval).name,
            framework=args.framework,
            api_key=args.openrouter_api_key,
            output_dir=args.output_dir,
            num_scenarios=args.num_scenarios
        ))
    else:
        # Full experiment
        runner = ExperimentRunner(
            output_dir=args.output_dir,
            openrouter_api_key=args.openrouter_api_key,
            run_ablations=args.ablation,
            dry_run=args.dry_run,
            live_monitor=args.live_monitor
        )
        asyncio.run(runner.run_full_experiment())


if __name__ == "__main__":
    main()
