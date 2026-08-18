"""
============================================================
Master Training Script
============================================================
Runs the complete experiment pipeline:
  1. Centralized baseline training
  2. Federated learning training
  3. Comparison experiments
  4. Visualization generation
  5. Results summary

Usage:
    python train.py                    # Run all experiments
    python train.py --mode centralized # Only centralized
    python train.py --mode federated   # Only federated
    python train.py --mode experiments # Run comparison experiments
============================================================
"""

import argparse
import json
import os
import sys
import time

from config import RESULTS_DIR, GRAPHS_DIR, EXPERIMENTS
from utils.logger import get_logger
from utils.helpers import set_seed, save_json
from utils.visualization import ResultVisualizer

logger = get_logger("MasterTrainer")


def run_centralized_baseline():
    """Run the centralized training baseline."""
    logger.info("\n" + "█" * 70)
    logger.info("  PHASE 1: CENTRALIZED BASELINE TRAINING")
    logger.info("█" * 70)
    
    from centralized import train_centralized
    return train_centralized()


def run_federated_training():
    """Run the main federated learning experiment."""
    logger.info("\n" + "█" * 70)
    logger.info("  PHASE 2: FEDERATED LEARNING TRAINING")
    logger.info("█" * 70)
    
    from federated import run_federated_learning
    return run_federated_learning()


def run_comparison_experiments():
    """Run various comparison experiments."""
    logger.info("\n" + "█" * 70)
    logger.info("  PHASE 3: COMPARISON EXPERIMENTS")
    logger.info("█" * 70)
    
    from federated import run_federated_learning
    experiment_results = {}
    
    # Experiment 1: IID vs Non-IID
    if EXPERIMENTS.get("iid_vs_noniid", False):
        logger.info("\n── Experiment: IID vs Non-IID ──")
        for dist_type in ["iid", "non_iid"]:
            result = run_federated_learning(
                distribution_type=dist_type,
                num_rounds=30,
            )
            experiment_results[f"distribution_{dist_type}"] = {
                "best_accuracy": result["best_accuracy"],
                "final_accuracy": result["final_metrics"]["accuracy"],
            }
    
    # Experiment 2: Varying number of clients
    if EXPERIMENTS.get("federated_vs_centralized", False):
        logger.info("\n── Experiment: Varying Clients ──")
        for n_clients in [2, 3, 5]:
            result = run_federated_learning(
                num_clients=n_clients,
                num_rounds=30,
            )
            experiment_results[f"clients_{n_clients}"] = {
                "best_accuracy": result["best_accuracy"],
                "final_accuracy": result["final_metrics"]["accuracy"],
            }
    
    # Experiment 3: Privacy-Accuracy tradeoff
    if EXPERIMENTS.get("privacy_accuracy_tradeoff", False):
        logger.info("\n── Experiment: Privacy-Accuracy Tradeoff ──")
        for dp_flag in [True, False]:
            result = run_federated_learning(
                dp_enabled=dp_flag,
                num_rounds=30,
            )
            label = "dp_enabled" if dp_flag else "dp_disabled"
            experiment_results[label] = {
                "best_accuracy": result["best_accuracy"],
                "final_accuracy": result["final_metrics"]["accuracy"],
            }
    
    # Save experiment results
    save_json(
        experiment_results,
        os.path.join(RESULTS_DIR, "experiments", "comparison_results.json"),
    )
    
    return experiment_results


def generate_visualizations():
    """Generate all plots from saved results."""
    logger.info("\n" + "█" * 70)
    logger.info("  PHASE 4: GENERATING VISUALIZATIONS")
    logger.info("█" * 70)
    
    viz = ResultVisualizer(save_dir=GRAPHS_DIR)
    plots = viz.generate_all_plots(results_dir=RESULTS_DIR)
    logger.info(f"Generated {len(plots)} visualizations in {GRAPHS_DIR}")
    return plots


def print_final_summary():
    """Print a comprehensive summary of all results."""
    logger.info("\n" + "═" * 70)
    logger.info("  FINAL EXPERIMENT SUMMARY")
    logger.info("═" * 70)
    
    # Centralized results
    cent_path = os.path.join(RESULTS_DIR, "centralized", "results.json")
    if os.path.exists(cent_path):
        with open(cent_path) as f:
            cent = json.load(f)
        logger.info("\n  ┌─ CENTRALIZED BASELINE ─────────────────────┐")
        tm = cent.get("test_metrics", {})
        logger.info(f"  │  Accuracy:  {tm.get('accuracy', 0):.4f}                      │")
        logger.info(f"  │  F1-Score:  {tm.get('f1_score', 0):.4f}                      │")
        logger.info(f"  │  AUC-ROC:   {tm.get('auc_roc', 0):.4f}                      │")
        logger.info(f"  │  Time:      {cent.get('training_time', 0):.2f}s                       │")
        logger.info(f"  └─────────────────────────────────────────────┘")
    
    # Federated results
    fed_path = os.path.join(RESULTS_DIR, "federated", "results.json")
    if os.path.exists(fed_path):
        with open(fed_path) as f:
            fed = json.load(f)
        logger.info("\n  ┌─ FEDERATED LEARNING ──────────────────────────┐")
        fm = fed.get("final_metrics", {})
        logger.info(f"  │  Best Accuracy: {fed.get('best_accuracy', 0):.4f}                    │")
        logger.info(f"  │  F1-Score:      {fm.get('f1_score', 0):.4f}                    │")
        logger.info(f"  │  AUC-ROC:       {fm.get('auc_roc', 0):.4f}                    │")
        logger.info(f"  │  Rounds:        {fed.get('total_rounds', 0)}                            │")
        logger.info(f"  │  Time:          {fed.get('total_time', 0):.2f}s                     │")
        logger.info(f"  └────────────────────────────────────────────────┘")
    
    logger.info("\n" + "═" * 70)
    logger.info("  All results saved to: " + RESULTS_DIR)
    logger.info("  All graphs saved to:  " + GRAPHS_DIR)
    logger.info("═" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Federated Learning Medical Classification - Training Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "centralized", "federated", "experiments", "visualize"],
        default="all",
        help="Training mode to run",
    )
    args = parser.parse_args()
    
    set_seed(42)
    start_time = time.time()
    
    logger.info("╔══════════════════════════════════════════════════════════════════╗")
    logger.info("║  Federated Learning - Privacy-Preserving Medical Classification ║")
    logger.info("║  M.Tech Final Year Project                                      ║")
    logger.info("╚══════════════════════════════════════════════════════════════════╝")
    
    if args.mode in ("all", "centralized"):
        run_centralized_baseline()
    
    if args.mode in ("all", "federated"):
        run_federated_training()
    
    if args.mode in ("all", "experiments"):
        run_comparison_experiments()
    
    if args.mode in ("all", "visualize"):
        generate_visualizations()
    
    print_final_summary()
    
    total = time.time() - start_time
    logger.info(f"\nTotal pipeline time: {total:.2f}s")


if __name__ == "__main__":
    main()
