"""
============================================================
Federated Learning Training Script
============================================================
Orchestrates the complete federated learning workflow:
  1. Load and partition data across hospital clients
  2. Initialize clients and server
  3. Run communication rounds with FedAvg
  4. Evaluate global model each round
  5. Save results and generate visualizations

Usage:
    python federated.py
============================================================
"""

import copy
import json
import os
import sys
import time
from typing import Dict, Any, List

import numpy as np
import torch

from config import (
    FL_CONFIG, DATASET_CONFIG, MODEL_CONFIG, DATA_DISTRIBUTION,
    PRIVACY_CONFIG, BYZANTINE_CONFIG, COMMUNICATION_CONFIG,
    CLIENT_NAMES, RESULTS_DIR, GRAPHS_DIR, MODELS_DIR,
)
from dataset.data_loader import MedicalDataLoader
from dataset.data_partitioner import DataPartitioner
from models.model_factory import create_model
from client.fl_client import FederatedClient
from server.fl_server import FederatedServer
from privacy.differential_privacy import DifferentialPrivacy
from utils.logger import get_logger
from utils.metrics import MetricsTracker
from utils.helpers import set_seed, get_device, save_json, Timer

logger = get_logger("FederatedTraining")


def run_federated_learning(
    dataset_name: str = None,
    num_clients: int = None,
    num_rounds: int = None,
    distribution_type: str = None,
    dp_enabled: bool = None,
    enforce_min_samples: bool = None,
    seed: int = 42,
    results_subdir: str = "federated",
) -> Dict[str, Any]:
    """
    Run the complete federated learning experiment.
    
    Args:
        dataset_name: Override dataset from config
        num_clients: Override number of clients
        num_rounds: Override number of rounds
        distribution_type: Override data distribution (iid/non_iid)
        dp_enabled: Override differential privacy toggle
    
    Returns:
        Complete experiment results dictionary
    """
    set_seed(seed)
    device = get_device()
    
    # Apply overrides
    dataset_name = dataset_name or DATASET_CONFIG["primary"]
    num_clients = num_clients or FL_CONFIG["num_clients"]
    num_rounds = num_rounds or FL_CONFIG["num_rounds"]
    distribution_type = distribution_type or DATA_DISTRIBUTION["type"]
    if dp_enabled is None:
        dp_enabled = PRIVACY_CONFIG["differential_privacy"]
    
    client_names = (
        CLIENT_NAMES[:num_clients] if num_clients <= len(CLIENT_NAMES)
        else [f"Hospital_{chr(65 + i)}" for i in range(num_clients)]
    )
    
    logger.info("=" * 70)
    logger.info("  FEDERATED LEARNING - PRIVACY-PRESERVING MEDICAL CLASSIFICATION")
    logger.info("=" * 70)
    logger.info(f"  Dataset:        {dataset_name}")
    logger.info(f"  Clients:        {num_clients} ({', '.join(client_names)})")
    logger.info(f"  Rounds:         {num_rounds}")
    logger.info(f"  Distribution:   {distribution_type}")
    logger.info(f"  Local Epochs:   {FL_CONFIG['local_epochs']}")
    logger.info(f"  DP Enabled:     {dp_enabled}")
    logger.info(f"  Device:         {device}")
    logger.info("=" * 70)
    
    # ═══════════════════════════════════════════════════════════════
    # STEP 1: Load and preprocess data
    # ═══════════════════════════════════════════════════════════════
    logger.info("\n[Step 1/5] Loading and preprocessing data...")
    
    loader = MedicalDataLoader(
        dataset_name=dataset_name,
        test_size=DATASET_CONFIG["test_size"],
        val_size=DATASET_CONFIG["val_size"],
        scaling_method=DATASET_CONFIG["scaling_method"],
    )
    X, y = loader.load_dataset()
    splits = loader.prepare_splits(X, y, balance_train=True)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    
    # ═══════════════════════════════════════════════════════════════
    # STEP 2: Partition data across clients
    # ═══════════════════════════════════════════════════════════════
    logger.info("\n[Step 2/5] Partitioning data across hospital clients...")
    
    partitioner = DataPartitioner(
        num_clients=num_clients,
        distribution_type=distribution_type,
        dirichlet_alpha=DATA_DISTRIBUTION["dirichlet_alpha"],
        min_samples_per_client=DATA_DISTRIBUTION["min_samples_per_client"],
        client_names=client_names,
        enforce_min_samples=(
            DATA_DISTRIBUTION["enforce_min_samples"]
            if enforce_min_samples is None else enforce_min_samples
        ),
    )
    client_data = partitioner.partition(X_train, y_train)
    noniid_degree = partitioner.compute_noniid_degree()
    logger.info(f"Non-IID degree: {noniid_degree:.4f}")
    
    # ═══════════════════════════════════════════════════════════════
    # STEP 3: Initialize model, clients, and server
    # ═══════════════════════════════════════════════════════════════
    logger.info("\n[Step 3/5] Initializing model, clients, and server...")
    
    global_model = create_model(
        model_type=MODEL_CONFIG["model_type"],
        input_dim=loader.num_features,
        num_classes=loader.num_classes,
        hidden_layers=MODEL_CONFIG["hidden_layers"],
        dropout_rate=MODEL_CONFIG["dropout_rate"],
        activation=MODEL_CONFIG["activation"],
    )
    
    logger.info(f"Model: {MODEL_CONFIG['model_type']} | Params: {sum(p.numel() for p in global_model.parameters()):,}")
    
    # Create privacy config for clients
    dp_config = PRIVACY_CONFIG.copy()
    dp_config["differential_privacy"] = dp_enabled
    
    # Initialize clients
    clients: Dict[str, FederatedClient] = {}
    for name in client_names:
        X_c, y_c = client_data[name]
        clients[name] = FederatedClient(
            client_id=name,
            model=global_model,
            train_data=(X_c, y_c),
            learning_rate=FL_CONFIG["learning_rate"],
            batch_size=FL_CONFIG["batch_size"],
            local_epochs=FL_CONFIG["local_epochs"],
            optimizer_name=FL_CONFIG["optimizer"],
            device=device,
            dp_config=dp_config,
        )
    
    # Initialize server
    server = FederatedServer(
        global_model=global_model,
        test_data=(X_test, y_test),
        val_data=(X_val, y_val),
        num_rounds=num_rounds,
        aggregation_strategy=FL_CONFIG["aggregation_strategy"],
        device=device,
        early_stopping_patience=FL_CONFIG["early_stopping_patience"],
        secure_aggregation=PRIVACY_CONFIG["secure_aggregation"],
        byzantine_config=BYZANTINE_CONFIG,
        results_dir=RESULTS_DIR,
    )
    
    # ═══════════════════════════════════════════════════════════════
    # STEP 4: Federated training loop
    # ═══════════════════════════════════════════════════════════════
    logger.info("\n[Step 4/5] Starting federated training...")
    
    total_start = time.time()
    all_client_results: Dict[str, List] = {name: [] for name in client_names}
    
    for round_num in range(1, num_rounds + 1):
        round_start = time.time()
        
        # Determine participating clients (dynamic participation)
        if FL_CONFIG["dynamic_participation"] and round_num > 1:
            n_participate = max(
                FL_CONFIG["min_fit_clients"],
                int(len(client_names) * FL_CONFIG["client_fraction"]),
            )
            participating = list(np.random.choice(
                client_names, size=min(n_participate, len(client_names)), replace=False
            ))
        else:
            participating = client_names
        
        # Distribute global weights to clients
        global_weights = server.get_global_weights()
        
        # Local training on each participating client
        client_weights = {}
        client_samples = {}
        
        for name in participating:
            client = clients[name]
            client.set_model_weights(global_weights)
            
            # Train locally
            result = client.train_local()
            
            if result.get("status") == "completed":
                client_weights[name] = client.get_model_weights()
                client_samples[name] = client.num_samples
                all_client_results[name].append(result)
                
                # Log client metrics
                server.metrics.log_client_round(
                    client_id=name,
                    round_num=round_num,
                    metrics={"accuracy": result.get("train_accuracy", 0)},
                    loss=result.get("train_loss", 0),
                    num_samples=client.num_samples,
                    training_time=result.get("training_time", 0),
                )
        
        # Sample-weighted mean of the local training loss/accuracy this round
        _tot = sum(client_samples.values()) or 1
        round_train_loss = sum(
            all_client_results[n][-1]["train_loss"] * client_samples[n]
            for n in client_weights
        ) / _tot
        round_train_acc = sum(
            all_client_results[n][-1]["train_accuracy"] * client_samples[n]
            for n in client_weights
        ) / _tot

        # Server aggregation
        agg_result = server.aggregate(
            client_weights, client_samples,
            client_train_loss=round_train_loss,
            client_train_accuracy=round_train_acc,
        )
        
        round_time = time.time() - round_start
        
        # Log progress
        acc = agg_result["test_metrics"].get("accuracy", 0)
        loss = agg_result["test_metrics"].get("test_loss", 0)
        
        if round_num % 5 == 0 or round_num == 1:
            logger.info(
                f"Round {round_num:3d}/{num_rounds} │ "
                f"Clients: {len(participating)} │ "
                f"Acc: {acc:.4f} │ Loss: {loss:.4f} │ "
                f"Best: {server.best_accuracy:.4f} │ "
                f"Time: {round_time:.2f}s"
            )
        
        # Log privacy metrics
        if dp_enabled:
            avg_epsilon = np.mean([
                c.dp.cumulative_epsilon for c in clients.values()
            ])
            privacy_score = np.mean([
                c.dp.compute_privacy_score() for c in clients.values()
            ])
            server.metrics.log_privacy(
                round_num=round_num,
                epsilon=avg_epsilon,
                delta=PRIVACY_CONFIG["dp_delta"],
                noise_level=PRIVACY_CONFIG["noise_multiplier"],
                privacy_score=privacy_score,
            )
        
        # Check early stopping
        if agg_result.get("early_stopped", False):
            break
    
    total_time = time.time() - total_start
    
    # ═══════════════════════════════════════════════════════════════
    # STEP 5: Save results
    # ═══════════════════════════════════════════════════════════════
    logger.info("\n[Step 5/5] Saving results...")
    
    # Restore the validation-selected checkpoint before the final test evaluation
    last_round_metrics = server.evaluate_global()
    server.load_best_model()
    final_metrics = server.evaluate_global()
    summary = server.get_training_summary()
    
    logger.info("=" * 70)
    logger.info("  FEDERATED LEARNING RESULTS")
    logger.info("=" * 70)
    logger.info(f"  Total Rounds:     {server.current_round}")
    logger.info(f"  Selected Round:   {server.best_round} (by validation accuracy)")
    logger.info(f"  Best Accuracy:    {server.best_accuracy:.4f}")
    logger.info(f"  Final Accuracy:   {final_metrics['accuracy']:.4f}")
    logger.info(f"  Final Precision:  {final_metrics['precision']:.4f}")
    logger.info(f"  Final Recall:     {final_metrics['recall']:.4f}")
    logger.info(f"  Final F1-Score:   {final_metrics['f1_score']:.4f}")
    logger.info(f"  Final AUC-ROC:    {final_metrics.get('auc_roc', 'N/A')}")
    logger.info(f"  Total Time:       {total_time:.2f}s")
    logger.info("=" * 70)
    
    # Save everything
    results = {
        "experiment": "federated_learning",
        "config": {
            "dataset": dataset_name,
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "distribution_type": distribution_type,
            "dp_enabled": dp_enabled,
            "local_epochs": FL_CONFIG["local_epochs"],
            "learning_rate": FL_CONFIG["learning_rate"],
            "model_type": MODEL_CONFIG["model_type"],
        },
        "final_metrics": final_metrics,
        "last_round_metrics": last_round_metrics,
        "selected_round": server.best_round,
        "seed": seed,
        "best_accuracy": server.best_accuracy,
        "total_rounds": server.current_round,
        "total_time": total_time,
        "summary": summary,
        "partition_stats": partitioner.get_stats(),
        "noniid_degree": noniid_degree,
        "dataset_info": loader.get_dataset_info(),
    }
    
    out_dir = os.path.join(RESULTS_DIR, results_subdir)
    os.makedirs(out_dir, exist_ok=True)
    save_json(results, os.path.join(out_dir, "results.json"))
    server.save_round_history(os.path.join(out_dir, "round_history.csv"))
    
    # Save metrics
    server.metrics.save_results("federated")
    
    # Save model
    server.save_global_model()
    
    logger.info("Federated training complete. All results saved.")
    return results


if __name__ == "__main__":
    results = run_federated_learning()
