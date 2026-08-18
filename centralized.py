"""
============================================================
Centralized Training Baseline
============================================================
Trains a standard centralized model on the complete dataset
for comparison with federated learning results.

Usage:
    python centralized.py
============================================================
"""

import copy
import json
import os
import sys
import time
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    DATASET_CONFIG, MODEL_CONFIG, RESULTS_DIR, GRAPHS_DIR, MODELS_DIR,
)
from dataset.data_loader import MedicalDataLoader
from models.model_factory import create_model
from utils.logger import get_logger
from utils.metrics import MetricsTracker
from utils.helpers import set_seed, get_device, save_json, EarlyStopping

logger = get_logger("CentralizedTraining")


def train_centralized(
    dataset_name: str = None,
    num_epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    model_type: str = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train a centralized model on the full dataset.
    
    Args:
        dataset_name: Dataset to use
        num_epochs: Total training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        model_type: Model architecture to use
    
    Returns:
        Dictionary containing training results
    """
    set_seed(seed)
    device = get_device()
    
    dataset_name = dataset_name or DATASET_CONFIG["primary"]
    model_type = model_type or MODEL_CONFIG["model_type"]
    
    logger.info("=" * 60)
    logger.info("CENTRALIZED TRAINING BASELINE")
    logger.info("=" * 60)
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Model: {model_type}")
    logger.info(f"Epochs: {num_epochs}, Batch: {batch_size}, LR: {learning_rate}")
    logger.info(f"Device: {device}")
    
    # ── Load & preprocess data ──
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
    
    # ── Create data loaders ──
    num_classes = loader.num_classes
    def make_loader(X, y, shuffle=True):
        xt = torch.FloatTensor(X)
        yt = torch.FloatTensor(y) if num_classes == 2 else torch.LongTensor(y)
        return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=shuffle)
    
    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)
    test_loader = make_loader(X_test, y_test, shuffle=False)
    
    # ── Create model ──
    model = create_model(
        model_type=model_type,
        input_dim=loader.num_features,
        num_classes=num_classes,
        hidden_layers=MODEL_CONFIG["hidden_layers"],
        dropout_rate=MODEL_CONFIG["dropout_rate"],
        activation=MODEL_CONFIG["activation"],
    ).to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # ── Setup training ──
    criterion = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=15, mode="max")
    
    # ── Training loop ──
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            
            if num_classes == 2:
                outputs = outputs.squeeze(-1)
                loss = criterion(outputs, batch_y)
                preds = (torch.sigmoid(outputs) > 0.5).float()
            else:
                loss = criterion(outputs, batch_y)
                preds = outputs.argmax(dim=1).float()
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(batch_X)
            train_correct += (preds == batch_y).sum().item()
            train_total += len(batch_X)
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                if num_classes == 2:
                    outputs = outputs.squeeze(-1)
                    loss = criterion(outputs, batch_y)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                else:
                    loss = criterion(outputs, batch_y)
                    preds = outputs.argmax(dim=1).float()
                val_loss += loss.item() * len(batch_X)
                val_correct += (preds == batch_y).sum().item()
                val_total += len(batch_X)
        
        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)
        avg_train_loss = train_loss / max(train_total, 1)
        avg_val_loss = val_loss / max(val_total, 1)
        
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            # deepcopy: state_dict() returns live tensor references, so a plain
            # .copy() of the dict would keep tracking subsequent training
            best_state = copy.deepcopy(model.state_dict())
        
        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d}/{num_epochs} │ "
                f"Train Loss: {avg_train_loss:.4f} │ Train Acc: {train_acc:.4f} │ "
                f"Val Loss: {avg_val_loss:.4f} │ Val Acc: {val_acc:.4f}"
            )
        
        if early_stopping(val_acc):
            logger.info(f"Early stopping at epoch {epoch}")
            break
    
    total_time = time.time() - start_time
    
    # ── Final test evaluation ──
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            if num_classes == 2:
                outputs = outputs.squeeze(-1)
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
            else:
                probs = torch.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    test_metrics = MetricsTracker.compute_metrics(
        np.array(all_labels), np.array(all_preds), np.array(all_probs)
    )
    
    logger.info("=" * 60)
    logger.info("CENTRALIZED TRAINING RESULTS")
    logger.info(f"  Test Accuracy:  {test_metrics['accuracy']:.4f}")
    logger.info(f"  Test Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Test Recall:    {test_metrics['recall']:.4f}")
    logger.info(f"  Test F1-Score:  {test_metrics['f1_score']:.4f}")
    logger.info(f"  Test AUC-ROC:   {test_metrics.get('auc_roc', 'N/A')}")
    logger.info(f"  Best Epoch:     {best_epoch} (selected on validation accuracy)")
    logger.info(f"  Training Time:  {total_time:.2f}s")
    logger.info("=" * 60)
    
    # ── Save results ──
    results = {
        "dataset": dataset_name,
        "model_type": model_type,
        "seed": seed,
        "num_epochs": epoch,
        "best_epoch": best_epoch,
        "training_time": total_time,
        "history": history,
        "test_metrics": test_metrics,
        "best_val_accuracy": best_val_acc,
        "dataset_info": loader.get_dataset_info(),
    }
    
    os.makedirs(os.path.join(RESULTS_DIR, "centralized"), exist_ok=True)
    save_json(results, os.path.join(RESULTS_DIR, "centralized", "results.json"))
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(best_state, os.path.join(MODELS_DIR, "centralized_best.pth"))
    
    logger.info("Centralized training complete. Results saved.")
    return results


if __name__ == "__main__":
    results = train_centralized()
