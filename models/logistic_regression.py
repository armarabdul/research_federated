"""
============================================================
Logistic Regression Baseline Model
============================================================
Simple logistic regression implemented in PyTorch for
baseline comparison with the neural network.
"""

import torch
import torch.nn as nn


class LogisticRegressionModel(nn.Module):
    """PyTorch-based logistic regression for baseline comparison."""
    
    def __init__(self, input_dim: int, num_classes: int = 2):
        super(LogisticRegressionModel, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        if num_classes == 2:
            self.linear = nn.Linear(input_dim, 1)
        else:
            self.linear = nn.Linear(input_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
