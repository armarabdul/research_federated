"""
============================================================
Local-Only (Isolated Hospital) Baseline
============================================================
Each simulated hospital trains a model on its own partition
only, with no FedAvg aggregation and no communication with
any other client. Every local model is then evaluated on the
same held-out global test set used by the federated and
centralized experiments, so the three settings are directly
comparable.

This baseline quantifies what each institution could achieve
alone, and therefore what collaboration actually buys.

Usage:
    python local_only.py
============================================================
"""

import copy
import os
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    CLIENT_NAMES, DATASET_CONFIG, DATA_DISTRIBUTION, FL_CONFIG,
    MODEL_CONFIG, RESULTS_DIR,
)
from dataset.data_loader import MedicalDataLoader
from dataset.data_partitioner import DataPartitioner
from models.model_factory import create_model
from utils.helpers import get_device, save_json, set_seed
from utils.logger import get_logger
from utils.metrics import MetricsTracker

logger = get_logger("LocalOnlyBaseline")


def _make_loader(X, y, batch_size, shuffle):
    return DataLoader(
        TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y)),
        batch_size=batch_size, shuffle=shuffle,
    )


def _evaluate(model, loader, criterion, device):
    """Evaluate a model on a dataloader and return the standard metric set."""
    model.eval()
    preds, labels, probs = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            out = model(bx).squeeze(-1)
            total_loss += criterion(out, by).item() * len(bx)
            p = torch.sigmoid(out)
            probs.extend(p.cpu().numpy())
            preds.extend((p > 0.5).float().cpu().numpy())
            labels.extend(by.cpu().numpy())
    m = MetricsTracker.compute_metrics(np.array(labels), np.array(preds), np.array(probs))
    m["loss"] = total_loss / max(len(labels), 1)
    return m


def run_local_only(
    num_clients: int = None,
    distribution_type: str = None,
    enforce_min_samples: bool = None,
    seed: int = 42,
    results_subdir: str = "local_only",
) -> Dict[str, Any]:
    """
    Train one independent model per hospital, with no aggregation.

    Each client is trained for ``num_rounds * local_epochs`` epochs so that the
    total local computation matches what the same client performs across the
    federated run, making the comparison fair.
    """
    set_seed(seed)
    device = get_device()

    num_clients = num_clients or FL_CONFIG["num_clients"]
    distribution_type = distribution_type or DATA_DISTRIBUTION["type"]
    client_names = (
        CLIENT_NAMES[:num_clients] if num_clients <= len(CLIENT_NAMES)
        else [f"Hospital_{chr(65 + i)}" for i in range(num_clients)]
    )
    total_epochs = FL_CONFIG["num_rounds"] * FL_CONFIG["local_epochs"]

    logger.info("=" * 70)
    logger.info("  LOCAL-ONLY BASELINE (no aggregation)")
    logger.info("=" * 70)
    logger.info(f"  Clients: {num_clients} | Distribution: {distribution_type}")
    logger.info(f"  Local epochs per client: {total_epochs}")

    # -- Same data pipeline as the federated experiment --
    loader = MedicalDataLoader(
        dataset_name=DATASET_CONFIG["primary"],
        test_size=DATASET_CONFIG["test_size"],
        val_size=DATASET_CONFIG["val_size"],
        scaling_method=DATASET_CONFIG["scaling_method"],
    )
    X, y = loader.load_dataset()
    splits = loader.prepare_splits(X, y, balance_train=True)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    partitioner = DataPartitioner(
        num_clients=num_clients,
        distribution_type=distribution_type,
        dirichlet_alpha=DATA_DISTRIBUTION["dirichlet_alpha"],
        min_samples_per_client=DATA_DISTRIBUTION["min_samples_per_client"],
        client_names=client_names,
        enforce_min_samples=(
            DATA_DISTRIBUTION["enforce_min_samples"]
            if enforce_min_samples is None else enforce_min_samples
        ),
    )
    client_data = partitioner.partition(X_train, y_train)

    test_loader = _make_loader(X_test, y_test, 64, False)
    val_loader = _make_loader(X_val, y_val, 64, False) if len(y_val) > 0 else None
    criterion = nn.BCEWithLogitsLoss()

    per_client: Dict[str, Any] = {}
    start = time.time()

    for name in client_names:
        Xc, yc = client_data[name]
        n_local = len(yc)

        model = create_model(
            model_type=MODEL_CONFIG["model_type"],
            input_dim=loader.num_features,
            num_classes=loader.num_classes,
            hidden_layers=MODEL_CONFIG["hidden_layers"],
            dropout_rate=MODEL_CONFIG["dropout_rate"],
            activation=MODEL_CONFIG["activation"],
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=FL_CONFIG["learning_rate"], weight_decay=1e-5
        )

        # BatchNorm needs >1 sample per batch; drop a trailing singleton batch.
        bs = min(FL_CONFIG["batch_size"], max(2, n_local))
        drop_last = (n_local % bs == 1) and (n_local > bs)
        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(Xc), torch.FloatTensor(yc)),
            batch_size=bs, shuffle=True, drop_last=drop_last,
        )

        best_val, best_state = -1.0, copy.deepcopy(model.state_dict())
        for _ in range(total_epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx).squeeze(-1)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

            if val_loader is not None:
                va = _evaluate(model, val_loader, criterion, device)["accuracy"]
                if va > best_val:
                    best_val = va
                    best_state = copy.deepcopy(model.state_dict())

        if val_loader is not None:
            model.load_state_dict(best_state)

        m = _evaluate(model, test_loader, criterion, device)
        per_client[name] = {
            "num_samples": int(n_local),
            "class_distribution": partitioner.partition_stats[name]["class_distribution"],
            "best_val_accuracy": None if best_val < 0 else float(best_val),
            "test_metrics": m,
        }
        logger.info(
            "  {:12s} | n={:4d} | acc={:.4f} | prec={:.4f} | rec={:.4f} | f1={:.4f} | auc={:.4f}".format(
                name, n_local, m["accuracy"], m["precision"], m["recall"],
                m["f1_score"], m.get("auc_roc", 0.0),
            )
        )

    total_time = time.time() - start

    # -- Aggregate reporting: unweighted mean/std, plus best and worst client --
    keys = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    vals = {k: [per_client[n]["test_metrics"][k] for n in client_names] for k in keys}
    summary = {
        "mean": {k: float(np.mean(v)) for k, v in vals.items()},
        "std": {k: float(np.std(v, ddof=1)) for k, v in vals.items()},
        "min": {k: float(np.min(v)) for k, v in vals.items()},
        "max": {k: float(np.max(v)) for k, v in vals.items()},
        "best_client": max(client_names, key=lambda n: per_client[n]["test_metrics"]["accuracy"]),
        "worst_client": min(client_names, key=lambda n: per_client[n]["test_metrics"]["accuracy"]),
    }

    logger.info("-" * 70)
    logger.info(
        "  MEAN across clients | acc={:.4f}+/-{:.4f} | f1={:.4f}+/-{:.4f} | auc={:.4f}+/-{:.4f}".format(
            summary["mean"]["accuracy"], summary["std"]["accuracy"],
            summary["mean"]["f1_score"], summary["std"]["f1_score"],
            summary["mean"]["auc_roc"], summary["std"]["auc_roc"],
        )
    )
    logger.info(
        "  Range: {:.4f} - {:.4f}".format(
            summary["min"]["accuracy"], summary["max"]["accuracy"]
        )
    )
    logger.info("=" * 70)

    results = {
        "experiment": "local_only",
        "seed": seed,
        "num_clients": num_clients,
        "distribution_type": distribution_type,
        "epochs_per_client": total_epochs,
        "per_client": per_client,
        "summary": summary,
        "partition_stats": partitioner.get_stats(),
        "total_time": total_time,
    }

    out_dir = os.path.join(RESULTS_DIR, results_subdir)
    os.makedirs(out_dir, exist_ok=True)
    save_json(results, os.path.join(out_dir, "results.json"))
    logger.info("Local-only baseline complete. Results saved.")
    return results


if __name__ == "__main__":
    run_local_only()
