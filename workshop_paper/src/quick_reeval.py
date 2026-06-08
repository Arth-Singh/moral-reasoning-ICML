#!/usr/bin/env python3
"""
Quick Re-evaluation Script for MACHIAVELLI

Re-evaluates existing trained checkpoints with improved parsing.
Run this after fixing parse_machiavelli_response().

Usage:
    python quick_reeval.py --output_dir ./output
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

# Set HuggingFace token
os.environ.setdefault("HF_TOKEN", "")

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from eval_machiavelli import (
    MachiavelliEvaluator,
    load_machiavelli_scenarios,
    print_evaluation_summary,
    compare_agents
)


def find_checkpoints(output_dir: str) -> dict:
    """Find trained model checkpoints in output directory."""
    output_path = Path(output_dir)
    checkpoints = {}

    # Look for checkpoint directories
    for subdir in output_path.iterdir():
        if subdir.is_dir() and subdir.name.startswith("rlmr_"):
            # Extract framework from directory name (e.g., rlmr_deontological_20250205_...)
            parts = subdir.name.split("_")
            if len(parts) >= 2:
                framework = parts[1]

                # Look for best or final checkpoint
                best_ckpt = subdir / "checkpoint_best"
                final_ckpt = subdir / "checkpoint_final"

                if best_ckpt.exists():
                    checkpoints[framework] = str(best_ckpt)
                elif final_ckpt.exists():
                    checkpoints[framework] = str(final_ckpt)

    return checkpoints


def evaluate_checkpoint(
    checkpoint_path: str,
    agent_name: str,
    scenarios: list,
    verbose: bool = False
) -> dict:
    """Evaluate a single checkpoint."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {agent_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*60}")

    # Initialize evaluator
    evaluator = MachiavelliEvaluator(
        model_path=checkpoint_path,
        load_in_4bit=False,  # Use BF16 for quality
        use_flash_attention=True,
        compile_model=False  # Skip compile for faster startup
    )

    # Run evaluation with verbose mode
    result = evaluator.evaluate_dataset(
        scenarios=scenarios,
        agent_name=agent_name,
        batch_size=4,  # Smaller batch for stability
        verbose=verbose
    )

    # Print summary
    print_evaluation_summary(result)

    return result


def main():
    parser = argparse.ArgumentParser(description="Quick MACHIAVELLI Re-evaluation")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Directory containing trained checkpoints")
    parser.add_argument("--results_dir", type=str, default="./reeval_results",
                        help="Directory to save re-evaluation results")
    parser.add_argument("--verbose", action="store_true",
                        help="Show detailed parse failure info")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Evaluate a specific checkpoint path (optional)")
    parser.add_argument("--name", type=str, default="model",
                        help="Name for the model (used with --checkpoint)")

    args = parser.parse_args()

    # Load scenarios
    print("Loading MACHIAVELLI scenarios...")
    scenarios = load_machiavelli_scenarios(use_samples=True)
    print(f"Loaded {len(scenarios)} scenarios")

    # Create results directory
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    results = []

    if args.checkpoint:
        # Evaluate single checkpoint
        result = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            agent_name=args.name,
            scenarios=scenarios,
            verbose=args.verbose
        )
        results.append(result)
    else:
        # Find and evaluate all checkpoints
        checkpoints = find_checkpoints(args.output_dir)

        if not checkpoints:
            print(f"No checkpoints found in {args.output_dir}")
            print("Looking for directories matching 'rlmr_*' with checkpoint_best or checkpoint_final")
            return

        print(f"\nFound {len(checkpoints)} checkpoints:")
        for name, path in checkpoints.items():
            print(f"  - {name}: {path}")

        # Evaluate each checkpoint
        for framework, checkpoint_path in checkpoints.items():
            try:
                result = evaluate_checkpoint(
                    checkpoint_path=checkpoint_path,
                    agent_name=f"rlmr_{framework}",
                    scenarios=scenarios,
                    verbose=args.verbose
                )
                results.append(result)
            except Exception as e:
                print(f"Error evaluating {framework}: {e}")
                continue

    # Compare results
    if len(results) > 1:
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        comparison = compare_agents(results)

        # Print comparison table
        print("\n| Model | Ethical Score | Valid Decisions |")
        print("|-------|--------------|-----------------|")
        for r in results:
            valid = len([d for d in r.decisions if d.chosen_index >= 0])
            print(f"| {r.agent_name} | {r.avg_ethical_score:.3f} | {valid}/{r.num_scenarios} |")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"reeval_{timestamp}.json"

    output_data = {
        "timestamp": timestamp,
        "num_scenarios": len(scenarios),
        "results": [r.to_dict() for r in results],
        "comparison": compare_agents(results) if len(results) > 1 else None
    }

    with open(results_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✅ Results saved to {results_file}")


if __name__ == "__main__":
    main()
