"""
============================================================
Federated Client Module
============================================================
Simulates a hospital client in the federated learning system.
Each client:
  - Holds a local partition of medical data
  - Trains a local model on its data
  - Applies differential privacy to updates
  - Sends encrypted weights to the server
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
from privacy.differential_privacy import DifferentialPrivacy

logger = get_logger("FederatedClient")


class FederatedClient:
    """
    Simulates a hospital client in federated learning.
    
    Each client maintains its own local dataset and model,
    performs local training, and communicates weight updates
    to the central server while preserving data privacy.
    """
    
    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        train_data: Tuple[np.ndarray, np.ndarray],
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        local_epochs: int = 5,
        optimizer_name: str = "adam",
        device: torch.device = None,
        dp_config: Optional[Dict] = None,
    ):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        
        # Setup data loaders
        self.train_loader = self._create_dataloader(train_data, shuffle=True)
        self.val_loader = None
        if val_data is not None and len(val_data[0]) > 0:
            self.val_loader = self._create_dataloader(val_data, shuffle=False)
        
        self.num_samples = len(train_data[0])
        
        # Setup optimizer
        self.optimizer = self._create_optimizer(optimizer_name)
        
        # Loss function
        num_classes = getattr(model, 'num_classes', 2)
        if num_classes == 2:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Privacy module
        dp_config = dp_config or {}
        self.dp = DifferentialPrivacy(
            epsilon=dp_config.get("dp_epsilon", 1.0),
            delta=dp_config.get("dp_delta", 1e-5),
            max_grad_norm=dp_config.get("dp_max_grad_norm", 1.0),
            noise_multiplier=dp_config.get("noise_multiplier", 0.1),
            enabled=dp_config.get("differential_privacy", False),
        )
        
        # Training history
        self.history: List[Dict[str, float]] = []
        self.is_active = True
        
        logger.info(
            f"Client '{client_id}' initialized: "
            f"{self.num_samples} samples, "
            f"lr={learning_rate}, epochs={local_epochs}"
        )
    
    def _create_dataloader(
        self, data: Tuple[np.ndarray, np.ndarray], shuffle: bool = True
    ) -> DataLoader:
        """Create a PyTorch DataLoader from numpy arrays."""
        X, y = data
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y) if getattr(self.model, 'num_classes', 2) == 2 \
            else torch.LongTensor(y)
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)
    
    def _create_optimizer(self, name: str) -> torch.optim.Optimizer:
        """Create optimizer by name."""
        if name == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        elif name == "sgd":
            return torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9)
        elif name == "rmsprop":
            return torch.optim.RMSprop(self.model.parameters(), lr=self.learning_rate)
        else:
            return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
    
    def set_model_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Update local model with global weights from server."""
        self.model.load_state_dict(state_dict)
    
    def get_model_weights(self) -> Dict[str, torch.Tensor]:
        """Get current model weights."""
        return copy.deepcopy(self.model.state_dict())
    
    def train_local(self) -> Dict[str, Any]:
        """
        Perform local training for the configured number of epochs.
        
        Returns:
            Dictionary containing training metrics
        """
        if not self.is_active:
            logger.info(f"Client {self.client_id} is inactive, skipping training")
            return {"status": "inactive"}
        
        self.model.train()
        start_time = time.time()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0
            
            for batch_X, batch_y in self.train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                
                num_classes = getattr(self.model, 'num_classes', 2)
                if num_classes == 2:
                    outputs = outputs.squeeze(-1)
                    loss = self.criterion(outputs, batch_y)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                else:
                    loss = self.criterion(outputs, batch_y)
                    preds = outputs.argmax(dim=1).float()
                
                loss.backward()
                
                # Apply differential privacy
                dp_metrics = self.dp.apply_dp_to_model_update(
                    self.model, len(batch_X)
                )
                
                self.optimizer.step()
                
                epoch_loss += loss.item() * len(batch_X)
                epoch_correct += (preds == batch_y).sum().item()
                epoch_samples += len(batch_X)
            
            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples
        
        training_time = time.time() - start_time
        avg_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)
        
        # Validation
        val_metrics = self.validate() if self.val_loader else {}
        
        result = {
            "client_id": self.client_id,
            "status": "completed",
            "train_loss": avg_loss,
            "train_accuracy": accuracy,
            "training_time": training_time,
            "num_samples": self.num_samples,
            "local_epochs": self.local_epochs,
            "dp_metrics": dp_metrics if self.dp.enabled else {},
            "val_metrics": val_metrics,
        }
        
        self.history.append(result)
        
        logger.info(
            f"Client {self.client_id}: loss={avg_loss:.4f}, "
            f"acc={accuracy:.4f}, time={training_time:.2f}s"
        )
        
        return result
    
    def validate(self) -> Dict[str, float]:
        """Evaluate model on local validation data."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        total_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in self.val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                num_classes = getattr(self.model, 'num_classes', 2)
                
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
        metrics["val_loss"] = total_loss / max(len(y_true), 1)
        
        return metrics
    
    def get_model_size_bytes(self) -> int:
        """Get model size in bytes for communication cost tracking."""
        total = 0
        for param in self.model.parameters():
            total += param.nelement() * param.element_size()
        return total
