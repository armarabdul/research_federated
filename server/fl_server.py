"""
============================================================
Federated Server Module
============================================================
Central aggregation server that:
  - Distributes global model to clients
  - Collects client updates
  - Performs FedAvg aggregation
  - Tracks global metrics
  - Manages communication rounds
============================================================
"""

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger
from utils.metrics import MetricsTracker
from utils.helpers import EarlyStopping
from privacy.secure_aggregation import SecureAggregator
from privacy.byzantine_detection import ByzantineDetector

logger = get_logger("FederatedServer")


class FederatedServer:
    """
    Central server for federated learning aggregation.
    
    Manages the global model, performs FedAvg aggregation,
    handles secure aggregation, and tracks experiment metrics.
    """
    
    def __init__(
        self,
        global_model: nn.Module,
        test_data: Tuple[np.ndarray, np.ndarray],
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        num_rounds: int = 50,
        aggregation_strategy: str = "fedavg",
        device: torch.device = None,
        early_stopping_patience: int = 10,
        secure_aggregation: bool = True,
        byzantine_config: Optional[Dict] = None,
        results_dir: str = "results",
    ):
        self.global_model = global_model
        self.num_rounds = num_rounds
        self.aggregation_strategy = aggregation_strategy
        self.device = device or torch.device("cpu")
        self.global_model.to(self.device)
        self.results_dir = results_dir
        
        # Test data
        X_test, y_test = test_data
        X_tensor = torch.FloatTensor(X_test)
        num_classes = getattr(global_model, 'num_classes', 2)
        y_tensor = torch.FloatTensor(y_test) if num_classes == 2 else torch.LongTensor(y_test)
        self.test_loader = DataLoader(
            TensorDataset(X_tensor, y_tensor), batch_size=64, shuffle=False
        )

        # Optional server-side validation set, used for model selection and
        # early stopping so that the test set is never used to pick a checkpoint.
        self.val_loader = None
        if val_data is not None and len(val_data[0]) > 0:
            Xv, yv = val_data
            yv_tensor = torch.FloatTensor(yv) if num_classes == 2 else torch.LongTensor(yv)
            self.val_loader = DataLoader(
                TensorDataset(torch.FloatTensor(Xv), yv_tensor),
                batch_size=64, shuffle=False,
            )
        
        if num_classes == 2:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Metrics tracker
        self.metrics = MetricsTracker(save_dir=results_dir)
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience, mode="max"
        )
        
        # Security modules
        self.secure_agg = SecureAggregator(enabled=secure_aggregation)
        byz_cfg = byzantine_config or {}
        self.byzantine_detector = ByzantineDetector(
            detection_method=byz_cfg.get("detection_method", "krum"),
            num_byzantine=byz_cfg.get("num_byzantine_clients", 0),
            enabled=byz_cfg.get("enabled", False),
        )
        
        # Training state
        self.current_round = 0
        self.round_history: List[Dict[str, Any]] = []
        self.best_accuracy = 0.0
        self.best_selection_score = -1.0
        self.best_round = 0
        self.best_model_state = None
        self.best_test_metrics: Dict[str, float] = {}
        self.round_records: List[Dict[str, Any]] = []
        
        logger.info(
            f"Server initialized: {num_rounds} rounds, "
            f"strategy={aggregation_strategy}"
        )
    
    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        """Get current global model weights."""
        return copy.deepcopy(self.global_model.state_dict())
    
    def aggregate(
        self,
        client_weights: Dict[str, Dict[str, torch.Tensor]],
        client_num_samples: Dict[str, int],
        client_train_loss: Optional[float] = None,
        client_train_accuracy: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Aggregate client model updates into the global model.

        Args:
            client_weights: Dict mapping client_id -> state_dict
            client_num_samples: Dict mapping client_id -> num training samples
            client_train_loss: Sample-weighted mean local training loss this round
            client_train_accuracy: Sample-weighted mean local training accuracy

        Returns:
            Aggregation result metrics
        """
        self.current_round += 1
        start_time = time.time()
        client_names = list(client_weights.keys())
        
        logger.info(f"Round {self.current_round}: Aggregating {len(client_names)} clients")
        
        # Byzantine detection
        filtered_weights, flagged = self.byzantine_detector.detect_and_filter(
            client_weights, client_names
        )
        
        # Perform aggregation
        if self.aggregation_strategy == "fedavg":
            new_weights = self._fedavg(filtered_weights, client_num_samples)
        elif self.aggregation_strategy == "fedprox":
            new_weights = self._fedavg(filtered_weights, client_num_samples)
        else:
            new_weights = self._fedavg(filtered_weights, client_num_samples)
        
        # Update global model
        self.global_model.load_state_dict(new_weights)
        
        # Evaluate global model on test (reporting) and validation (selection)
        test_metrics = self.evaluate_global()
        val_metrics = self.evaluate_val()

        agg_time = time.time() - start_time
        
        # Communication cost
        comm_bytes = sum(
            sum(p.nelement() * p.element_size() for p in w.values())
            for w in client_weights.values()
        )
        
        # Log metrics
        self.metrics.log_global_round(
            round_num=self.current_round,
            metrics=test_metrics,
            loss=test_metrics.get("test_loss", 0),
            training_time=agg_time,
            communication_cost=comm_bytes,
        )
        
        self.metrics.log_communication(
            round_num=self.current_round,
            bytes_sent=comm_bytes,
            bytes_received=comm_bytes // len(client_names),
            compressed_size=comm_bytes,
        )
        
        # Track best model using validation accuracy when available, so the
        # test set is never used to select a checkpoint.
        accuracy = test_metrics.get("accuracy", 0)
        selection_metric = (
            val_metrics.get("accuracy", 0) if val_metrics else accuracy
        )
        if selection_metric > self.best_selection_score:
            self.best_selection_score = selection_metric
            self.best_round = self.current_round
            self.best_model_state = copy.deepcopy(new_weights)
            self.best_test_metrics = copy.deepcopy(test_metrics)
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy

        # Flat per-round record for convergence analysis / CSV export
        self.round_records.append({
            "round": self.current_round,
            "num_clients": len(client_names),
            "train_loss": client_train_loss,
            "train_accuracy": client_train_accuracy,
            "val_loss": val_metrics.get("val_loss"),
            "val_accuracy": val_metrics.get("accuracy"),
            "test_loss": test_metrics.get("test_loss"),
            "test_accuracy": test_metrics.get("accuracy"),
            "test_precision": test_metrics.get("precision"),
            "test_recall": test_metrics.get("recall"),
            "test_f1": test_metrics.get("f1_score"),
            "test_auc_roc": test_metrics.get("auc_roc"),
            "communication_bytes": comm_bytes,
            "aggregation_time": agg_time,
        })

        round_result = {
            "round": self.current_round,
            "num_clients": len(client_names),
            "flagged_clients": flagged,
            "aggregation_time": agg_time,
            "communication_bytes": comm_bytes,
            "test_metrics": test_metrics,
            "val_metrics": val_metrics,
            "best_accuracy": self.best_accuracy,
        }
        self.round_history.append(round_result)

        # Check early stopping (on the selection metric, not the test set)
        if self.early_stopping(selection_metric):
            logger.info(f"Early stopping triggered at round {self.current_round}")
            round_result["early_stopped"] = True
        
        logger.info(
            f"Round {self.current_round}: "
            f"accuracy={accuracy:.4f}, "
            f"best={self.best_accuracy:.4f}"
        )
        
        return round_result
    
    def _fedavg(
        self,
        client_weights: Dict[str, Dict[str, torch.Tensor]],
        client_num_samples: Dict[str, int],
    ) -> Dict[str, torch.Tensor]:
        """
        Federated Averaging (FedAvg) algorithm.
        Weighted average of client model parameters proportional
        to the number of local training samples.
        """
        client_names = list(client_weights.keys())
        total_samples = sum(client_num_samples.get(n, 1) for n in client_names)
        
        # Initialize with zeros
        avg_weights = {}
        first_client = client_names[0]
        for key in client_weights[first_client]:
            avg_weights[key] = torch.zeros_like(client_weights[first_client][key]).float()
        
        # Weighted sum
        for name in client_names:
            weight = client_num_samples.get(name, 1) / total_samples
            for key in avg_weights:
                avg_weights[key] += client_weights[name][key].float() * weight
        
        return avg_weights
    
    def evaluate_global(self) -> Dict[str, float]:
        """Evaluate the global model on the test set."""
        return self._evaluate(self.test_loader)

    def evaluate_val(self) -> Dict[str, float]:
        """Evaluate the global model on the server-side validation set."""
        if self.val_loader is None:
            return {}
        metrics = self._evaluate(self.val_loader)
        metrics["val_loss"] = metrics.pop("test_loss", 0.0)
        return metrics

    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Run the global model over a dataloader and compute metrics."""
        self.global_model.eval()
        all_preds, all_labels, all_probs = [], [], []
        total_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.global_model(batch_X)
                num_classes = getattr(self.global_model, 'num_classes', 2)
                
                if num_classes == 2:
                    outputs = outputs.squeeze(-1)
                    loss = self.criterion(outputs, batch_y)
                    probs = torch.sigmoid(outputs)
                    preds = (probs > 0.5).float()
                else:
                    loss = self.criterion(outputs, batch_y)
                    probs = torch.softmax(outputs, dim=1)
                    preds = outputs.argmax(dim=1).float()
                
                total_loss += loss.item() * len(batch_X)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)
        
        metrics = MetricsTracker.compute_metrics(y_true, y_pred, y_prob)
        metrics["test_loss"] = total_loss / max(len(y_true), 1)
        
        return metrics
    
    def save_global_model(self, filepath: str = None) -> str:
        """Save the best global model checkpoint."""
        if filepath is None:
            os.makedirs(os.path.join(self.results_dir, "checkpoints"), exist_ok=True)
            filepath = os.path.join(
                self.results_dir, "checkpoints", "best_global_model.pth"
            )
        
        state = self.best_model_state or self.global_model.state_dict()
        torch.save({
            "model_state_dict": state,
            "best_accuracy": self.best_accuracy,
            "round": self.current_round,
        }, filepath)
        
        logger.info(f"Global model saved to {filepath}")
        return filepath
    
    def load_best_model(self) -> None:
        """Restore the checkpoint chosen by the validation-based selection."""
        if self.best_model_state is not None:
            self.global_model.load_state_dict(self.best_model_state)
            logger.info(
                f"Restored best global model from round {self.best_round} "
                f"(selection score {self.best_selection_score:.4f})"
            )

    def save_round_history(self, filepath: str) -> str:
        """Write the per-round convergence record to CSV for verification."""
        import csv

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if not self.round_records:
            logger.warning("No round records to save")
            return filepath

        fieldnames = list(self.round_records[0].keys())
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.round_records)

        logger.info(f"Round-by-round history saved to {filepath}")
        return filepath

    def get_training_summary(self) -> Dict[str, Any]:
        """Generate a complete training summary."""
        accuracies = [r["test_metrics"].get("accuracy", 0) for r in self.round_history]
        losses = [r["test_metrics"].get("test_loss", 0) for r in self.round_history]
        
        return {
            "total_rounds": self.current_round,
            "best_accuracy": self.best_accuracy,
            "best_round": self.best_round,
            "best_selection_score": self.best_selection_score,
            "selected_test_metrics": self.best_test_metrics,
            "final_accuracy": accuracies[-1] if accuracies else 0,
            "accuracy_history": accuracies,
            "loss_history": losses,
            "round_records": self.round_records,
            "total_communication_bytes": sum(
                r.get("communication_bytes", 0) for r in self.round_history
            ),
        }
