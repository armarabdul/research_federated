"""
============================================================
Model Explainability Module
============================================================
Provides SHAP and feature importance analysis for
medical prediction interpretation.
============================================================
"""

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("Explainability")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class ModelExplainer:
    """Provides SHAP-based model explainability for medical predictions."""
    
    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str] = None,
        class_names: List[str] = None,
        save_dir: str = "graphs",
    ):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.model.eval()
    
    def _predict_fn(self, X: np.ndarray) -> np.ndarray:
        """Prediction function wrapper for SHAP."""
        self.model.eval()
        with torch.no_grad():
            tensor = torch.FloatTensor(X)
            output = self.model(tensor)
            num_classes = getattr(self.model, 'num_classes', 2)
            if num_classes == 2:
                probs = torch.sigmoid(output.squeeze(-1))
                return probs.numpy()
            else:
                return torch.softmax(output, dim=1).numpy()
    
    def compute_shap_values(
        self, X_background: np.ndarray, X_explain: np.ndarray
    ) -> Optional[np.ndarray]:
        """Compute SHAP values for a set of samples."""
        if not HAS_SHAP:
            logger.warning("SHAP not installed. Skipping explainability.")
            return None
        
        try:
            explainer = shap.KernelExplainer(self._predict_fn, X_background[:50])
            shap_values = explainer.shap_values(X_explain[:20])
            return shap_values
        except Exception as e:
            logger.error(f"SHAP computation failed: {e}")
            return None
    
    def plot_feature_importance(
        self, X_data: np.ndarray, title: str = "Feature Importance"
    ) -> str:
        """Plot feature importance using SHAP or gradient-based method."""
        if not HAS_MPL:
            return ""
        
        # Use gradient-based feature importance as fallback
        self.model.eval()
        tensor = torch.FloatTensor(X_data[:100])
        tensor.requires_grad_(True)
        
        output = self.model(tensor)
        num_classes = getattr(self.model, 'num_classes', 2)
        if num_classes == 2:
            output = output.squeeze(-1)
            target = torch.sigmoid(output).sum()
        else:
            target = output.sum()
        
        target.backward()
        
        importance = tensor.grad.abs().mean(dim=0).numpy()
        
        # Sort by importance
        indices = np.argsort(importance)[::-1]
        names = self.feature_names if self.feature_names else [f"Feature {i}" for i in range(len(importance))]
        
        fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.4)))
        
        top_n = min(20, len(indices))
        top_indices = indices[:top_n]
        
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, top_n))
        ax.barh(
            [names[i] for i in top_indices[::-1]],
            importance[top_indices[::-1]],
            color=colors[::-1],
        )
        ax.set_xlabel("Mean Absolute Gradient")
        ax.set_title(title)
        
        path = os.path.join(self.save_dir, "feature_importance.png")
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Feature importance plot saved: {path}")
        return path
    
    def get_feature_ranking(self, X_data: np.ndarray) -> List[Dict]:
        """Get ranked feature importance scores."""
        self.model.eval()
        tensor = torch.FloatTensor(X_data[:100])
        tensor.requires_grad_(True)
        
        output = self.model(tensor)
        num_classes = getattr(self.model, 'num_classes', 2)
        if num_classes == 2:
            target = torch.sigmoid(output.squeeze(-1)).sum()
        else:
            target = output.sum()
        
        target.backward()
        importance = tensor.grad.abs().mean(dim=0).numpy()
        
        names = self.feature_names or [f"Feature {i}" for i in range(len(importance))]
        
        ranking = sorted(
            [{"feature": names[i], "importance": float(importance[i])} for i in range(len(importance))],
            key=lambda x: x["importance"],
            reverse=True,
        )
        return ranking
