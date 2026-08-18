"""
============================================================
Neural Network Model for Medical Classification
============================================================
Configurable feedforward neural network with dropout,
batch normalization, and flexible architecture.
"""

import torch
import torch.nn as nn
from typing import List


class MedicalNN(nn.Module):
    """
    Deep Neural Network for medical data classification.
    
    Architecture: Input -> [Linear -> BatchNorm -> ReLU -> Dropout] x N -> Output
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int] = None,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
        activation: str = "relu",
    ):
        super(MedicalNN, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = [128, 64, 32]
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Build layers dynamically
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.1, inplace=True))
            elif activation == "elu":
                layers.append(nn.ELU(inplace=True))
            else:
                layers.append(nn.ReLU(inplace=True))
            
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Output layer
        if num_classes == 2:
            self.classifier = nn.Linear(prev_dim, 1)
        else:
            self.classifier = nn.Linear(prev_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        output = self.classifier(features)
        return output
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the classification layer."""
        return self.feature_extractor(x)
