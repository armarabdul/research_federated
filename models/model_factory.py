"""
============================================================
Model Factory
============================================================
Creates model instances based on configuration.
"""

import torch.nn as nn
from models.neural_network import MedicalNN
from models.logistic_regression import LogisticRegressionModel


def create_model(
    model_type: str,
    input_dim: int,
    num_classes: int = 2,
    hidden_layers: list = None,
    dropout_rate: float = 0.3,
    activation: str = "relu",
) -> nn.Module:
    """
    Factory function to create model instances.
    
    Args:
        model_type: 'neural_network' or 'logistic_regression'
        input_dim: Number of input features
        num_classes: Number of output classes
        hidden_layers: List of hidden layer sizes (for NN)
        dropout_rate: Dropout probability (for NN)
        activation: Activation function name (for NN)
    
    Returns:
        PyTorch model instance
    """
    if model_type == "neural_network":
        return MedicalNN(
            input_dim=input_dim,
            hidden_layers=hidden_layers or [128, 64, 32],
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            activation=activation,
        )
    elif model_type == "logistic_regression":
        return LogisticRegressionModel(
            input_dim=input_dim,
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'neural_network' or 'logistic_regression'")
