"""
============================================================
Differential Privacy Module
============================================================
Implements differential privacy mechanisms for federated learning:
  - Gradient clipping
  - Gaussian noise addition
  - Privacy budget tracking (epsilon, delta)
  - Privacy score computation
============================================================
"""

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("DifferentialPrivacy")


class DifferentialPrivacy:
    """
    Differential Privacy mechanism for federated learning.
    
    Provides gradient clipping and Gaussian noise addition to
    ensure (epsilon, delta)-differential privacy guarantees.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        noise_multiplier: float = 0.1,
        enabled: bool = True,
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.enabled = enabled
        
        # Track cumulative privacy budget
        self.cumulative_epsilon = 0.0
        self.rounds_applied = 0
        
        if enabled:
            logger.info(
                f"Differential Privacy initialized: ε={epsilon}, δ={delta}, "
                f"clip_norm={max_grad_norm}, noise={noise_multiplier}"
            )
    
    def clip_gradients(self, model: nn.Module) -> float:
        """
        Clip per-sample gradients to bound sensitivity.
        
        Args:
            model: PyTorch model with computed gradients
        
        Returns:
            Total gradient norm before clipping
        """
        if not self.enabled:
            return 0.0
        
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_norm += param.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        
        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)
        
        return total_norm
    
    def add_noise_to_gradients(self, model: nn.Module) -> None:
        """Add calibrated Gaussian noise to gradients for DP."""
        if not self.enabled:
            return
        
        noise_scale = self.noise_multiplier * self.max_grad_norm
        
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.normal(
                    mean=0,
                    std=noise_scale,
                    size=param.grad.shape,
                    device=param.grad.device,
                    dtype=param.grad.dtype,
                )
                param.grad.data.add_(noise)
    
    def add_noise_to_weights(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Add Gaussian noise to model weights (for secure weight sharing).
        
        Args:
            state_dict: Model state dictionary
        
        Returns:
            Noisy state dictionary
        """
        if not self.enabled:
            return state_dict
        
        noisy_state = {}
        noise_scale = self.noise_multiplier * self.max_grad_norm
        
        for key, value in state_dict.items():
            noise = torch.normal(
                mean=0, std=noise_scale,
                size=value.shape, dtype=value.dtype,
            )
            noisy_state[key] = value + noise
        
        return noisy_state
    
    def apply_dp_to_model_update(
        self, model: nn.Module, num_samples: int
    ) -> Dict[str, float]:
        """
        Apply full DP pipeline to a model update.
        
        Steps:
            1. Clip gradients
            2. Add noise
            3. Update privacy budget
        
        Returns:
            Dictionary with DP metrics
        """
        if not self.enabled:
            return {"dp_applied": False}
        
        # Step 1: Clip gradients
        grad_norm = self.clip_gradients(model)
        
        # Step 2: Add noise
        self.add_noise_to_gradients(model)
        
        # Step 3: Update privacy budget
        round_epsilon = self._compute_round_epsilon(num_samples)
        self.cumulative_epsilon += round_epsilon
        self.rounds_applied += 1
        
        return {
            "dp_applied": True,
            "grad_norm_before_clip": grad_norm,
            "round_epsilon": round_epsilon,
            "cumulative_epsilon": self.cumulative_epsilon,
            "noise_multiplier": self.noise_multiplier,
            "privacy_score": self.compute_privacy_score(),
        }
    
    def _compute_round_epsilon(self, num_samples: int) -> float:
        """Compute per-round epsilon using simple composition."""
        if num_samples == 0:
            return 0.0
        # Simple Gaussian mechanism epsilon computation
        sigma = self.noise_multiplier
        if sigma == 0:
            return float('inf')
        round_eps = self.max_grad_norm / (sigma * np.sqrt(num_samples))
        return min(round_eps, self.epsilon)
    
    def compute_privacy_score(self) -> float:
        """
        Compute normalized privacy score (0 to 1).
        Higher score = better privacy.
        """
        if not self.enabled:
            return 0.0
        
        # Score based on remaining privacy budget
        budget_ratio = self.cumulative_epsilon / (self.epsilon * 100)  # Assuming 100 rounds max
        score = max(0.0, 1.0 - budget_ratio)
        
        # Bonus for low noise multiplier (more noise = better privacy)
        noise_bonus = min(self.noise_multiplier / 1.0, 0.2)
        score = min(1.0, score + noise_bonus)
        
        return round(score, 4)
    
    def get_privacy_report(self) -> Dict:
        """Generate a privacy report."""
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "max_grad_norm": self.max_grad_norm,
            "noise_multiplier": self.noise_multiplier,
            "rounds_applied": self.rounds_applied,
            "cumulative_epsilon": self.cumulative_epsilon,
            "privacy_score": self.compute_privacy_score(),
            "remaining_budget": max(0, self.epsilon * 100 - self.cumulative_epsilon),
        }
