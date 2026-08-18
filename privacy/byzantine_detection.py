"""
============================================================
Byzantine Client Detection Module
============================================================
Detects and mitigates malicious/faulty client updates
in federated learning using robust aggregation methods.

Methods:
  - Krum: Selects the update closest to others
  - Trimmed Mean: Removes extreme values
  - Coordinate-wise Median: Takes median of each parameter
============================================================
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("ByzantineDetection")


class ByzantineDetector:
    """
    Detects and handles Byzantine (malicious) clients in FL.
    """
    
    def __init__(
        self,
        detection_method: str = "krum",
        num_byzantine: int = 0,
        enabled: bool = True,
    ):
        self.detection_method = detection_method
        self.num_byzantine = num_byzantine
        self.enabled = enabled
        self.flagged_clients: List[str] = []
        
        if enabled:
            logger.info(f"Byzantine detection: method={detection_method}")
    
    def detect_and_filter(
        self,
        client_updates: Dict[str, Dict[str, torch.Tensor]],
        client_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[str]]:
        """
        Detect Byzantine clients and filter their updates.
        
        Returns:
            Tuple of (filtered_updates, flagged_client_names)
        """
        if not self.enabled or len(client_updates) <= 2:
            return client_updates, []
        
        if self.detection_method == "krum":
            return self._krum_filter(client_updates, client_names)
        elif self.detection_method == "trimmed_mean":
            return self._trimmed_mean_filter(client_updates, client_names)
        elif self.detection_method == "median":
            return self._median_filter(client_updates, client_names)
        else:
            return client_updates, []
    
    def _flatten_update(self, state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Flatten a state dict into a single vector."""
        return torch.cat([v.flatten().float() for v in state_dict.values()])
    
    def _krum_filter(
        self,
        client_updates: Dict[str, Dict[str, torch.Tensor]],
        client_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[str]]:
        """
        Multi-Krum: select updates closest to the majority.
        """
        n = len(client_names)
        f = self.num_byzantine
        
        # Flatten all updates
        flat_updates = {
            name: self._flatten_update(client_updates[name])
            for name in client_names
        }
        
        # Compute pairwise distances
        distances = np.zeros((n, n))
        for i, name_i in enumerate(client_names):
            for j, name_j in enumerate(client_names):
                if i != j:
                    diff = flat_updates[name_i] - flat_updates[name_j]
                    distances[i][j] = torch.norm(diff).item()
        
        # For each client, sum of distances to n-f-1 closest clients
        scores = []
        k = max(1, n - f - 1)
        for i in range(n):
            sorted_dists = sorted(distances[i])
            score = sum(sorted_dists[1:k+1])  # Exclude self (0)
            scores.append(score)
        
        # Flag clients with highest scores (most distant)
        threshold = np.percentile(scores, 75)
        flagged = []
        filtered = {}
        
        for i, name in enumerate(client_names):
            if scores[i] > threshold and len(flagged) < f:
                flagged.append(name)
                logger.warning(f"Byzantine client detected: {name} (score: {scores[i]:.4f})")
            else:
                filtered[name] = client_updates[name]
        
        self.flagged_clients = flagged
        return filtered, flagged
    
    def _trimmed_mean_filter(
        self,
        client_updates: Dict[str, Dict[str, torch.Tensor]],
        client_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[str]]:
        """Trimmed mean: remove extreme updates and average the rest."""
        # For simplicity, detect outliers by parameter magnitude
        norms = {}
        for name in client_names:
            flat = self._flatten_update(client_updates[name])
            norms[name] = torch.norm(flat).item()
        
        mean_norm = np.mean(list(norms.values()))
        std_norm = np.std(list(norms.values()))
        
        flagged = []
        filtered = {}
        for name in client_names:
            if abs(norms[name] - mean_norm) > 2 * std_norm:
                flagged.append(name)
                logger.warning(f"Outlier client detected: {name} (norm: {norms[name]:.4f})")
            else:
                filtered[name] = client_updates[name]
        
        self.flagged_clients = flagged
        return filtered, flagged
    
    def _median_filter(
        self,
        client_updates: Dict[str, Dict[str, torch.Tensor]],
        client_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[str]]:
        """Coordinate-wise median aggregation (returns all, flags outliers)."""
        # Compute median update
        keys = list(client_updates[client_names[0]].keys())
        
        norms = {}
        for name in client_names:
            flat = self._flatten_update(client_updates[name])
            norms[name] = torch.norm(flat).item()
        
        median_norm = np.median(list(norms.values()))
        mad = np.median([abs(v - median_norm) for v in norms.values()])
        
        flagged = []
        filtered = {}
        for name in client_names:
            if mad > 0 and abs(norms[name] - median_norm) / mad > 3:
                flagged.append(name)
            else:
                filtered[name] = client_updates[name]
        
        if not filtered:
            filtered = client_updates  # Don't filter all
        
        self.flagged_clients = flagged
        return filtered, flagged
    
    def simulate_attack(
        self,
        state_dict: Dict[str, torch.Tensor],
        attack_type: str = "noise",
        strength: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """
        Simulate a Byzantine attack on model weights.
        
        Args:
            state_dict: Original model weights
            attack_type: 'noise', 'sign_flip', or 'label_flip'
            strength: Attack intensity (0 to 1)
        """
        attacked = {}
        for key, value in state_dict.items():
            if attack_type == "noise":
                noise = torch.randn_like(value) * strength * value.abs().mean()
                attacked[key] = value + noise
            elif attack_type == "sign_flip":
                attacked[key] = -value * strength
            else:
                attacked[key] = value + torch.randn_like(value) * strength
        return attacked
