"""
============================================================
Metrics Tracking and Evaluation Module
============================================================
Comprehensive metrics computation, tracking, and storage
for federated learning experiments.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class MetricsTracker:
    """
    Tracks and computes metrics across federated learning rounds.
    Supports per-client and global metrics tracking.
    """
    
    def __init__(self, num_clients: int = 5, save_dir: str = "results"):
        self.num_clients = num_clients
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Global metrics across rounds
        self.global_metrics: List[Dict[str, Any]] = []
        
        # Per-client metrics across rounds
        self.client_metrics: Dict[str, List[Dict[str, Any]]] = {}
        
        # Communication cost tracking
        self.communication_costs: List[Dict[str, float]] = []
        
        # Training time tracking
        self.training_times: List[Dict[str, float]] = []
        
        # Privacy metrics
        self.privacy_metrics: List[Dict[str, float]] = []
    
    @staticmethod
    def compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute comprehensive classification metrics.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (for AUC-ROC)
        
        Returns:
            Dictionary containing all computed metrics
        """
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        
        # AUC-ROC (only for binary classification with probabilities)
        if y_prob is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    metrics["auc_roc"] = float(roc_auc_score(y_true, y_prob))
                else:
                    metrics["auc_roc"] = float(
                        roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
                    )
            except ValueError:
                metrics["auc_roc"] = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
        
        # Classification report
        metrics["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        
        return metrics
    
    def log_global_round(
        self,
        round_num: int,
        metrics: Dict[str, float],
        loss: float,
        training_time: float = 0.0,
        communication_cost: float = 0.0,
    ) -> None:
        """Log metrics for a global aggregation round."""
        entry = {
            "round": round_num,
            "loss": loss,
            "training_time": training_time,
            "communication_cost": communication_cost,
            "timestamp": time.time(),
            **metrics,
        }
        self.global_metrics.append(entry)
    
    def log_client_round(
        self,
        client_id: str,
        round_num: int,
        metrics: Dict[str, float],
        loss: float,
        num_samples: int = 0,
        training_time: float = 0.0,
    ) -> None:
        """Log metrics for a specific client in a round."""
        if client_id not in self.client_metrics:
            self.client_metrics[client_id] = []
        
        entry = {
            "round": round_num,
            "loss": loss,
            "num_samples": num_samples,
            "training_time": training_time,
            "timestamp": time.time(),
            **metrics,
        }
        self.client_metrics[client_id].append(entry)
    
    def log_communication(
        self,
        round_num: int,
        bytes_sent: float,
        bytes_received: float,
        compressed_size: float = 0.0,
    ) -> None:
        """Log communication cost for a round."""
        self.communication_costs.append({
            "round": round_num,
            "bytes_sent": bytes_sent,
            "bytes_received": bytes_received,
            "compressed_size": compressed_size,
            "compression_ratio": compressed_size / bytes_sent if bytes_sent > 0 else 0,
            "total_bytes": bytes_sent + bytes_received,
        })
    
    def log_privacy(
        self,
        round_num: int,
        epsilon: float,
        delta: float,
        noise_level: float,
        privacy_score: float,
    ) -> None:
        """Log privacy metrics for a round."""
        self.privacy_metrics.append({
            "round": round_num,
            "epsilon": epsilon,
            "delta": delta,
            "noise_level": noise_level,
            "privacy_score": privacy_score,
        })
    
    def get_best_round(self, metric: str = "accuracy") -> Dict[str, Any]:
        """Get the best performing round based on a metric."""
        if not self.global_metrics:
            return {}
        return max(self.global_metrics, key=lambda x: x.get(metric, 0))
    
    def get_latest_metrics(self) -> Dict[str, Any]:
        """Get the most recent global metrics."""
        if not self.global_metrics:
            return {}
        return self.global_metrics[-1]
    
    def get_client_comparison(self, metric: str = "accuracy") -> Dict[str, List[float]]:
        """Get per-client metric values across rounds for comparison."""
        comparison = {}
        for client_id, rounds in self.client_metrics.items():
            comparison[client_id] = [r.get(metric, 0) for r in rounds]
        return comparison
    
    def compute_privacy_score(self, epsilon: float, delta: float) -> float:
        """
        Compute a normalized privacy score (0-1, higher = more private).
        Based on the privacy budget consumed.
        """
        # Score decreases as epsilon increases (less privacy)
        score = max(0, 1 - (epsilon / 10.0))
        # Penalize high delta
        if delta > 1e-3:
            score *= 0.5
        return round(score, 4)
    
    def save_results(self, experiment_name: str = "default") -> str:
        """Save all tracked metrics to JSON files."""
        exp_dir = os.path.join(self.save_dir, experiment_name)
        os.makedirs(exp_dir, exist_ok=True)
        
        results = {
            "global_metrics": self.global_metrics,
            "client_metrics": self.client_metrics,
            "communication_costs": self.communication_costs,
            "privacy_metrics": self.privacy_metrics,
            "summary": self._generate_summary(),
        }
        
        filepath = os.path.join(exp_dir, "metrics.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, default=str)
        
        return filepath
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate a summary of all tracked metrics."""
        summary = {}
        
        if self.global_metrics:
            accuracies = [m.get("accuracy", 0) for m in self.global_metrics]
            losses = [m.get("loss", 0) for m in self.global_metrics]
            summary["total_rounds"] = len(self.global_metrics)
            summary["best_accuracy"] = max(accuracies)
            summary["best_accuracy_round"] = accuracies.index(max(accuracies)) + 1
            summary["final_accuracy"] = accuracies[-1]
            summary["final_loss"] = losses[-1]
            summary["avg_accuracy"] = np.mean(accuracies)
        
        if self.communication_costs:
            total_bytes = sum(c["total_bytes"] for c in self.communication_costs)
            summary["total_communication_bytes"] = total_bytes
            summary["total_communication_mb"] = total_bytes / (1024 * 1024)
        
        if self.training_times:
            total_time = sum(t.get("total", 0) for t in self.training_times)
            summary["total_training_time"] = total_time
        
        return summary
