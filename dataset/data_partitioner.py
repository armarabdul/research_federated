"""
============================================================
Data Partitioner Module
============================================================
Partitions dataset across multiple federated clients to simulate
realistic hospital data distributions.

Supports:
  - IID (Independent and Identically Distributed) partitioning
  - Non-IID partitioning via Dirichlet distribution
  - Custom class-imbalance per client
============================================================
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("DataPartitioner")


class DataPartitioner:
    """
    Partitions a dataset across multiple federated clients.
    
    Simulates realistic hospital data distributions where each
    hospital may have different amounts of data and different
    class distributions.
    """
    
    def __init__(
        self,
        num_clients: int = 5,
        distribution_type: str = "non_iid",
        dirichlet_alpha: float = 0.5,
        min_samples_per_client: int = 20,
        random_state: int = 42,
        client_names: Optional[List[str]] = None,
        enforce_min_samples: bool = False,
    ):
        """
        Initialize the data partitioner.
        
        Args:
            num_clients: Number of clients (hospitals)
            distribution_type: 'iid', 'non_iid', or 'dirichlet'
            dirichlet_alpha: Controls non-IID degree (lower = more heterogeneous)
            min_samples_per_client: Minimum samples each client must have
            random_state: Random seed
            client_names: Custom names for clients
            enforce_min_samples: Redraw the Dirichlet proportions until every
                client holds at least ``min_samples_per_client`` samples. This
                yields heterogeneous but non-degenerate hospital partitions.
        """
        self.num_clients = num_clients
        self.distribution_type = distribution_type
        self.dirichlet_alpha = dirichlet_alpha
        self.min_samples_per_client = min_samples_per_client
        self.enforce_min_samples = enforce_min_samples
        self.random_state = random_state
        self.client_names = client_names or [f"Hospital_{chr(65 + i)}" for i in range(num_clients)]
        
        np.random.seed(random_state)
        
        # Store partition statistics
        self.partition_stats: Dict[str, Dict] = {}
    
    def partition(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Partition data across clients based on the configured distribution.
        
        Args:
            X: Feature matrix (n_samples x n_features)
            y: Label vector (n_samples,)
        
        Returns:
            Dictionary mapping client_name -> (X_client, y_client)
        """
        logger.info(
            f"Partitioning {len(y)} samples across {self.num_clients} clients "
            f"using '{self.distribution_type}' distribution"
        )
        
        if self.distribution_type == "iid":
            client_data = self._partition_iid(X, y)
        elif self.distribution_type == "non_iid":
            client_data = self._partition_non_iid_dirichlet(X, y)
        elif self.distribution_type == "dirichlet":
            client_data = self._partition_non_iid_dirichlet(X, y)
        else:
            raise ValueError(f"Unknown distribution type: {self.distribution_type}")
        
        # Compute and log statistics
        self._compute_stats(client_data, y)
        self._log_partition_info(client_data)
        
        return client_data
    
    def _partition_iid(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        IID partitioning: randomly shuffle and split equally.
        Each client gets approximately the same number of samples
        with similar class distributions.
        """
        n_samples = len(y)
        indices = np.random.permutation(n_samples)
        
        # Split indices into approximately equal chunks
        chunks = np.array_split(indices, self.num_clients)
        
        client_data = {}
        for i, name in enumerate(self.client_names):
            idx = chunks[i]
            client_data[name] = (X[idx], y[idx])
        
        return client_data
    
    def _partition_non_iid_dirichlet(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Non-IID partitioning using Dirichlet distribution.
        
        The Dirichlet distribution controls how class proportions
        vary across clients. Lower alpha = more heterogeneous.
        
        alpha → 0: Each client gets samples from only one class
        alpha → ∞: Equivalent to IID distribution
        """
        n_samples = len(y)
        classes = np.unique(y)
        n_classes = len(classes)

        max_attempts = 200 if self.enforce_min_samples else 1
        for attempt in range(1, max_attempts + 1):
            client_indices = self._draw_dirichlet_indices(X, y, classes)
            sizes = [len(client_indices[name]) for name in self.client_names]
            if not self.enforce_min_samples or min(sizes) >= self.min_samples_per_client:
                if self.enforce_min_samples:
                    logger.info(
                        f"Dirichlet partition accepted after {attempt} draw(s); "
                        f"smallest client holds {min(sizes)} samples "
                        f"(minimum required: {self.min_samples_per_client})"
                    )
                break
        else:
            logger.warning(
                f"Could not satisfy min_samples_per_client={self.min_samples_per_client} "
                f"after {max_attempts} draws; using the last partition "
                f"(smallest client: {min(sizes)} samples)"
            )

        # Create client data
        client_data = {}
        for name in self.client_names:
            idx = np.array(client_indices[name])
            if len(idx) == 0:
                idx = np.random.choice(n_samples, self.min_samples_per_client, replace=False)
            np.random.shuffle(idx)
            client_data[name] = (X[idx], y[idx])

        return client_data

    def _draw_dirichlet_indices(
        self, X: np.ndarray, y: np.ndarray, classes: np.ndarray
    ) -> Dict[str, List[int]]:
        """Draw one Dirichlet allocation of sample indices to clients."""
        client_indices = {name: [] for name in self.client_names}

        for cls in classes:
            cls_indices = np.where(y == cls)[0]
            np.random.shuffle(cls_indices)
            
            # Sample proportions from Dirichlet distribution
            proportions = np.random.dirichlet(
                [self.dirichlet_alpha] * self.num_clients
            )
            
            # Ensure minimum samples per client
            proportions = np.maximum(proportions, 0.01)
            proportions = proportions / proportions.sum()
            
            # Split class indices according to proportions
            split_points = (np.cumsum(proportions) * len(cls_indices)).astype(int)
            split_points[-1] = len(cls_indices)  # Ensure all samples are assigned
            
            prev = 0
            for i, name in enumerate(self.client_names):
                client_indices[name].extend(cls_indices[prev:split_points[i]])
                prev = split_points[i]

        return client_indices
    
    def partition_with_custom_ratios(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_ratios: Dict[str, List[float]],
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Partition data with custom class ratios per client.
        
        Args:
            X: Feature matrix
            y: Label vector
            class_ratios: Dict mapping client_name -> list of class proportions
                e.g., {"Hospital_A": [0.8, 0.2]} means 80% class 0, 20% class 1
        
        Returns:
            Dictionary mapping client_name -> (X_client, y_client)
        """
        classes = np.unique(y)
        n_per_client = len(y) // self.num_clients
        
        # Index by class
        class_indices = {cls: np.where(y == cls)[0].tolist() for cls in classes}
        for cls in classes:
            np.random.shuffle(class_indices[cls])
        
        client_data = {}
        for name in self.client_names:
            ratios = class_ratios.get(name, [1.0 / len(classes)] * len(classes))
            ratios = np.array(ratios)
            ratios = ratios / ratios.sum()  # Normalize
            
            client_idx = []
            for cls, ratio in zip(classes, ratios):
                n_cls = max(int(n_per_client * ratio), self.min_samples_per_client // len(classes))
                available = class_indices[cls]
                take = min(n_cls, len(available))
                client_idx.extend(available[:take])
                class_indices[cls] = available[take:]
            
            client_idx = np.array(client_idx)
            np.random.shuffle(client_idx)
            client_data[name] = (X[client_idx], y[client_idx])
        
        self._compute_stats(client_data, y)
        self._log_partition_info(client_data)
        return client_data
    
    def _compute_stats(
        self,
        client_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
        y_full: np.ndarray,
    ) -> None:
        """Compute partition statistics for each client."""
        classes = np.unique(y_full)
        
        for name, (X_c, y_c) in client_data.items():
            unique, counts = np.unique(y_c, return_counts=True)
            class_dist = {int(cls): int(cnt) for cls, cnt in zip(unique, counts)}
            
            # Fill in zero counts for missing classes
            for cls in classes:
                if int(cls) not in class_dist:
                    class_dist[int(cls)] = 0
            
            total = len(y_c)
            class_proportions = {cls: cnt / total if total > 0 else 0 for cls, cnt in class_dist.items()}
            
            self.partition_stats[name] = {
                "num_samples": total,
                "num_features": X_c.shape[1] if len(X_c) > 0 else 0,
                "class_distribution": class_dist,
                "class_proportions": class_proportions,
                "fraction_of_total": total / len(y_full) if len(y_full) > 0 else 0,
            }
    
    def _log_partition_info(
        self, client_data: Dict[str, Tuple[np.ndarray, np.ndarray]]
    ) -> None:
        """Log partition information."""
        logger.info("=" * 60)
        logger.info("Data Partition Summary")
        logger.info("=" * 60)
        
        for name in self.client_names:
            stats = self.partition_stats.get(name, {})
            n = stats.get("num_samples", 0)
            dist = stats.get("class_distribution", {})
            frac = stats.get("fraction_of_total", 0)
            logger.info(
                f"  {name:15s} │ Samples: {n:5d} │ "
                f"Distribution: {dist} │ Fraction: {frac:.2%}"
            )
        
        logger.info("=" * 60)
    
    def get_stats(self) -> Dict[str, Dict]:
        """Return partition statistics."""
        return self.partition_stats
    
    def compute_noniid_degree(self) -> float:
        """
        Compute a metric for the degree of non-IID-ness across clients.
        
        Uses Earth Mover's Distance (EMD) between client distributions
        and the uniform distribution. Returns average EMD across clients.
        
        Returns:
            Float between 0 (perfect IID) and 1 (extreme non-IID)
        """
        if not self.partition_stats:
            return 0.0
        
        emd_scores = []
        for name, stats in self.partition_stats.items():
            proportions = list(stats.get("class_proportions", {}).values())
            if not proportions:
                continue
            n_classes = len(proportions)
            uniform = [1.0 / n_classes] * n_classes
            # L1 distance from uniform distribution
            emd = sum(abs(p - u) for p, u in zip(proportions, uniform)) / 2
            emd_scores.append(emd)
        
        return np.mean(emd_scores) if emd_scores else 0.0
