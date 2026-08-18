"""
============================================================
Visualization Module
============================================================
Generates publication-quality plots for experimental results:
  - Accuracy/loss curves
  - Client comparison charts
  - Confusion matrices
  - Communication cost analysis
  - Privacy metrics
============================================================
"""

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("Visualization")

# Try to import plotting libraries
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    logger.warning("matplotlib/seaborn not available. Plotting disabled.")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


class ResultVisualizer:
    """Generates publication-quality visualizations for FL experiments."""
    
    def __init__(self, save_dir: str = "graphs", dpi: int = 150):
        self.save_dir = save_dir
        self.dpi = dpi
        os.makedirs(save_dir, exist_ok=True)
        
        if HAS_MATPLOTLIB:
            plt.style.use("seaborn-v0_8-darkgrid")
            plt.rcParams.update({
                "font.size": 12,
                "axes.titlesize": 14,
                "axes.labelsize": 12,
                "figure.figsize": (10, 6),
                "figure.dpi": dpi,
            })
    
    def plot_global_accuracy(
        self, accuracy_history: List[float], title: str = "Global Model Accuracy"
    ) -> str:
        """Plot global accuracy over communication rounds."""
        if not HAS_MATPLOTLIB:
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        rounds = range(1, len(accuracy_history) + 1)
        
        ax.plot(rounds, accuracy_history, "b-o", markersize=3, linewidth=2, label="Global Accuracy")
        ax.fill_between(rounds, accuracy_history, alpha=0.1, color="blue")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        
        path = os.path.join(self.save_dir, "global_accuracy.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_training_loss(
        self, loss_history: List[float], title: str = "Training Loss"
    ) -> str:
        """Plot training loss over rounds."""
        if not HAS_MATPLOTLIB:
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        rounds = range(1, len(loss_history) + 1)
        
        ax.plot(rounds, loss_history, "r-", linewidth=2, label="Loss")
        ax.fill_between(rounds, loss_history, alpha=0.1, color="red")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        path = os.path.join(self.save_dir, "training_loss.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_client_comparison(
        self,
        client_accuracies: Dict[str, List[float]],
        title: str = "Client Accuracy Comparison",
    ) -> str:
        """Plot per-client accuracy across rounds."""
        if not HAS_MATPLOTLIB:
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.Set2(np.linspace(0, 1, len(client_accuracies)))
        
        for (name, accs), color in zip(client_accuracies.items(), colors):
            rounds = range(1, len(accs) + 1)
            ax.plot(rounds, accs, "-o", markersize=3, linewidth=1.5, label=name, color=color)
        
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Training Accuracy")
        ax.set_title(title)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.grid(True, alpha=0.3)
        
        path = os.path.join(self.save_dir, "client_comparison.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_confusion_matrix(
        self,
        confusion_mat: List[List[int]],
        class_names: List[str] = None,
        title: str = "Confusion Matrix",
    ) -> str:
        """Plot confusion matrix heatmap."""
        if not HAS_MATPLOTLIB:
            return ""
        
        cm = np.array(confusion_mat)
        if class_names is None:
            class_names = [f"Class {i}" for i in range(len(cm))]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, cbar_kws={"label": "Count"},
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title)
        
        path = os.path.join(self.save_dir, "confusion_matrix.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_federated_vs_centralized(
        self,
        fed_accuracy: List[float],
        cent_accuracy: List[float],
        title: str = "Federated vs Centralized Learning",
    ) -> str:
        """Compare federated and centralized learning curves."""
        if not HAS_MATPLOTLIB:
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(
            range(1, len(fed_accuracy) + 1), fed_accuracy,
            "b-o", markersize=3, linewidth=2, label="Federated Learning"
        )
        ax.plot(
            range(1, len(cent_accuracy) + 1), cent_accuracy,
            "r-s", markersize=3, linewidth=2, label="Centralized Learning"
        )
        
        ax.set_xlabel("Epoch / Round")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        
        path = os.path.join(self.save_dir, "federated_vs_centralized.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_communication_cost(
        self, comm_data: List[Dict], title: str = "Communication Cost"
    ) -> str:
        """Plot communication cost over rounds."""
        if not HAS_MATPLOTLIB or not comm_data:
            return ""
        
        rounds = [d["round"] for d in comm_data]
        costs_mb = [d["total_bytes"] / (1024 * 1024) for d in comm_data]
        cumulative = np.cumsum(costs_mb)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.bar(rounds, costs_mb, color="steelblue", alpha=0.7)
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Communication Cost (MB)")
        ax1.set_title("Per-Round Communication")
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(rounds, cumulative, "g-", linewidth=2)
        ax2.fill_between(rounds, cumulative, alpha=0.1, color="green")
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Cumulative Cost (MB)")
        ax2.set_title("Cumulative Communication")
        ax2.grid(True, alpha=0.3)
        
        path = os.path.join(self.save_dir, "communication_cost.png")
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_privacy_metrics(
        self, privacy_data: List[Dict], title: str = "Privacy Metrics"
    ) -> str:
        """Plot privacy metrics over rounds."""
        if not HAS_MATPLOTLIB or not privacy_data:
            return ""
        
        rounds = [d["round"] for d in privacy_data]
        epsilons = [d["epsilon"] for d in privacy_data]
        scores = [d["privacy_score"] for d in privacy_data]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(rounds, epsilons, "r-o", markersize=3, linewidth=2)
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Cumulative ε (Epsilon)")
        ax1.set_title("Privacy Budget Consumption")
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(rounds, scores, "g-o", markersize=3, linewidth=2)
        ax2.fill_between(rounds, scores, alpha=0.1, color="green")
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Privacy Score")
        ax2.set_title("Privacy Score (Higher = Better)")
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, alpha=0.3)
        
        path = os.path.join(self.save_dir, "privacy_metrics.png")
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_data_distribution(
        self, partition_stats: Dict[str, Dict], title: str = "Data Distribution"
    ) -> str:
        """Plot data distribution across clients."""
        if not HAS_MATPLOTLIB:
            return ""
        
        client_names = list(partition_stats.keys())
        
        # Get all classes
        all_classes = set()
        for stats in partition_stats.values():
            all_classes.update(stats.get("class_distribution", {}).keys())
        all_classes = sorted(all_classes, key=lambda x: int(x))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar chart: samples per client
        samples = [partition_stats[n]["num_samples"] for n in client_names]
        colors = plt.cm.Set2(np.linspace(0, 1, len(client_names)))
        ax1.bar(client_names, samples, color=colors)
        ax1.set_xlabel("Client (Hospital)")
        ax1.set_ylabel("Number of Samples")
        ax1.set_title("Samples per Client")
        ax1.tick_params(axis="x", rotation=45)
        
        # Stacked bar: class distribution per client
        bottom = np.zeros(len(client_names))
        class_colors = plt.cm.Paired(np.linspace(0, 1, len(all_classes)))
        
        for cls, color in zip(all_classes, class_colors):
            values = [
                partition_stats[n].get("class_distribution", {}).get(str(cls), 0)
                for n in client_names
            ]
            ax2.bar(client_names, values, bottom=bottom, label=f"Class {cls}", color=color)
            bottom += np.array(values)
        
        ax2.set_xlabel("Client (Hospital)")
        ax2.set_ylabel("Number of Samples")
        ax2.set_title("Class Distribution per Client")
        ax2.legend()
        ax2.tick_params(axis="x", rotation=45)
        
        path = os.path.join(self.save_dir, "data_distribution.png")
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def plot_privacy_accuracy_tradeoff(
        self,
        epsilons: List[float],
        accuracies: List[float],
        title: str = "Privacy vs Accuracy Tradeoff",
    ) -> str:
        """Plot the tradeoff between privacy budget and accuracy."""
        if not HAS_MATPLOTLIB:
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epsilons, accuracies, "ro-", markersize=8, linewidth=2)
        
        for eps, acc in zip(epsilons, accuracies):
            ax.annotate(f"ε={eps}", (eps, acc), textcoords="offset points",
                       xytext=(10, 5), fontsize=9)
        
        ax.set_xlabel("Privacy Budget (ε)")
        ax.set_ylabel("Test Accuracy")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        path = os.path.join(self.save_dir, "privacy_accuracy_tradeoff.png")
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return path
    
    def generate_all_plots(self, results_dir: str = "results") -> List[str]:
        """Generate all plots from saved results."""
        generated = []
        
        # Load federated results
        fed_path = os.path.join(results_dir, "federated", "results.json")
        if os.path.exists(fed_path):
            with open(fed_path) as f:
                fed_results = json.load(f)
            
            summary = fed_results.get("summary", {})
            
            if "accuracy_history" in summary:
                p = self.plot_global_accuracy(summary["accuracy_history"])
                if p: generated.append(p)
            
            if "loss_history" in summary:
                p = self.plot_training_loss(summary["loss_history"])
                if p: generated.append(p)
            
            if "partition_stats" in fed_results:
                p = self.plot_data_distribution(fed_results["partition_stats"])
                if p: generated.append(p)
            
            cm = fed_results.get("final_metrics", {}).get("confusion_matrix")
            if cm:
                class_names = fed_results.get("dataset_info", {}).get("class_names")
                p = self.plot_confusion_matrix(cm, class_names)
                if p: generated.append(p)
        
        # Load metrics for detailed plots
        metrics_path = os.path.join(results_dir, "federated", "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                metrics = json.load(f)
            
            comm_data = metrics.get("communication_costs", [])
            if comm_data:
                p = self.plot_communication_cost(comm_data)
                if p: generated.append(p)
            
            privacy_data = metrics.get("privacy_metrics", [])
            if privacy_data:
                p = self.plot_privacy_metrics(privacy_data)
                if p: generated.append(p)
            
            client_metrics = metrics.get("client_metrics", {})
            if client_metrics:
                client_accs = {
                    name: [r.get("accuracy", 0) for r in rounds]
                    for name, rounds in client_metrics.items()
                }
                p = self.plot_client_comparison(client_accs)
                if p: generated.append(p)
        
        # Federated vs Centralized
        cent_path = os.path.join(results_dir, "centralized", "results.json")
        if os.path.exists(fed_path) and os.path.exists(cent_path):
            with open(cent_path) as f:
                cent_results = json.load(f)
            
            fed_acc = fed_results.get("summary", {}).get("accuracy_history", [])
            cent_acc = cent_results.get("history", {}).get("val_acc", [])
            
            if fed_acc and cent_acc:
                p = self.plot_federated_vs_centralized(fed_acc, cent_acc)
                if p: generated.append(p)
        
        logger.info(f"Generated {len(generated)} plots")
        return generated
