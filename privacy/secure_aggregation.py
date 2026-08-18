"""
============================================================
Secure Aggregation Module
============================================================
Simulates secure aggregation protocols for federated learning.
Implements masked weight aggregation and secret sharing concepts.
============================================================
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("SecureAggregation")


class SecureAggregator:
    """
    Simulates secure aggregation for federated learning.
    
    Implements:
      - Random masking of model weights
      - Simulated secret sharing
      - Encrypted weight transfer simulation
      - Secure sum computation
    """
    
    def __init__(self, num_clients: int = 5, enabled: bool = True):
        self.num_clients = num_clients
        self.enabled = enabled
        self.masks: Dict[str, Dict[str, torch.Tensor]] = {}
        
        if enabled:
            logger.info(f"Secure Aggregation initialized for {num_clients} clients")
    
    def generate_masks(
        self, state_dict: Dict[str, torch.Tensor], client_id: str
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Generate random masks for a client's model weights.
        
        The mask is added to the weights before transmission,
        and the server subtracts the sum of all masks during aggregation.
        
        Args:
            state_dict: Client's model state dictionary
            client_id: Unique client identifier
        
        Returns:
            Tuple of (masked_weights, mask)
        """
        if not self.enabled:
            return state_dict, {}
        
        mask = {}
        masked_weights = {}
        
        for key, value in state_dict.items():
            # Generate random mask
            m = torch.randn_like(value) * 0.01
            mask[key] = m
            masked_weights[key] = value + m
        
        self.masks[client_id] = mask
        return masked_weights, mask
    
    def unmask_aggregation(
        self,
        aggregated_weights: Dict[str, torch.Tensor],
        participating_clients: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Remove masks from aggregated weights.
        
        Args:
            aggregated_weights: Sum of masked client weights
            participating_clients: List of client IDs that participated
        
        Returns:
            Unmasked aggregated weights
        """
        if not self.enabled:
            return aggregated_weights
        
        unmasked = {}
        for key, value in aggregated_weights.items():
            total_mask = torch.zeros_like(value)
            for client_id in participating_clients:
                if client_id in self.masks and key in self.masks[client_id]:
                    total_mask += self.masks[client_id][key]
            unmasked[key] = value - total_mask
        
        # Clear masks after use
        self.masks.clear()
        return unmasked
    
    def simulate_secret_sharing(
        self, value: torch.Tensor, num_shares: int = None
    ) -> List[torch.Tensor]:
        """
        Simulate Shamir's secret sharing by splitting a value into shares.
        
        Args:
            value: The secret value to split
            num_shares: Number of shares to create
        
        Returns:
            List of shares that sum to the original value
        """
        if num_shares is None:
            num_shares = self.num_clients
        
        shares = []
        remaining = value.clone()
        
        for i in range(num_shares - 1):
            share = torch.randn_like(value) * 0.1
            shares.append(share)
            remaining -= share
        
        shares.append(remaining)
        return shares
    
    def reconstruct_secret(self, shares: List[torch.Tensor]) -> torch.Tensor:
        """Reconstruct the secret from shares."""
        return sum(shares)
    
    def compute_communication_overhead(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Compute the communication overhead of secure aggregation."""
        original_size = sum(
            p.nelement() * p.element_size() for p in state_dict.values()
        )
        # Masks add 100% overhead (same size as original)
        mask_overhead = original_size if self.enabled else 0
        
        return {
            "original_bytes": original_size,
            "mask_overhead_bytes": mask_overhead,
            "total_bytes": original_size + mask_overhead,
            "overhead_ratio": 2.0 if self.enabled else 1.0,
        }
