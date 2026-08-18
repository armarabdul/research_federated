"""
============================================================
Full Experiment Suite (multi-seed)
============================================================
Runs every experiment reported in the manuscript and writes
machine-readable results so that each published number can be
traced back to a specific run.

Experiments
-----------
  1. Centralized baseline                    (all training data pooled)
  2. Local-only baseline                     (each hospital alone, no aggregation)
  3. Federated FedAvg - severe non-IID       (main configuration)
  4. Federated FedAvg - moderate non-IID     (minimum client size enforced)
  5. Federated FedAvg - IID                  (distribution ablation)
  6. Scalability sweep                       (3 / 5 / 7 / 10 clients)

Every configuration is repeated over several random seeds and
reported as mean +/- standard deviation.

Usage:
    python run_all_experiments.py
============================================================
"""

import csv
import json
import os
import time
from typing import Any, Dict, List

import numpy as np

from centralized import train_centralized
from config import RESULTS_DIR
from federated import run_federated_learning
from local_only import run_local_only
from utils.helpers import save_json
from utils.logger import get_logger

logger = get_logger("ExperimentSuite")

SEEDS: List[int] = [42, 1, 2, 3, 4]
SCALABILITY_SEEDS: List[int] = [42, 1, 2]
METRIC_KEYS = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]

SUITE_DIR = os.path.join(RESULTS_DIR, "suite")


def _agg(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    """Aggregate a list of metric dicts into mean/std/n."""
    out: Dict[str, Any] = {"n_runs": len(runs)}
    for k in METRIC_KEYS:
        vals = [r[k] for r in runs if r.get(k) is not None]
        if not vals:
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "values": [float(v) for v in vals],
        }
    return out


def _pick(metrics: Dict[str, Any]) -> Dict[str, float]:
    return {k: metrics.get(k) for k in METRIC_KEYS}


def run_suite() -> Dict[str, Any]:
    os.makedirs(SUITE_DIR, exist_ok=True)
    suite: Dict[str, Any] = {}
    t0 = time.time()

    # ── 1. Centralized ────────────────────────────────────────────────
    logger.info("\n" + "#" * 70 + "\n#  CENTRALIZED BASELINE\n" + "#" * 70)
    runs = []
    for seed in SEEDS:
        r = train_centralized(seed=seed)
        runs.append(_pick(r["test_metrics"]))
        logger.info(f"  seed {seed}: acc={runs[-1]['accuracy']:.4f}")
    suite["centralized"] = _agg(runs)

    # ── 2. Local-only (severe non-IID partition, as in the main run) ──
    logger.info("\n" + "#" * 70 + "\n#  LOCAL-ONLY BASELINE\n" + "#" * 70)
    runs, per_client_acc = [], {}
    for seed in SEEDS:
        r = run_local_only(seed=seed, results_subdir=f"suite/local_only_seed{seed}")
        runs.append({k: r["summary"]["mean"][k] for k in METRIC_KEYS})
        for name, info in r["per_client"].items():
            per_client_acc.setdefault(name, []).append(info["test_metrics"]["accuracy"])
        logger.info(f"  seed {seed}: mean client acc={runs[-1]['accuracy']:.4f}")
    suite["local_only"] = _agg(runs)
    suite["local_only"]["per_client_accuracy"] = {
        n: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "values": v}
        for n, v in per_client_acc.items()
    }

    # ── 3-5. Federated variants ───────────────────────────────────────
    fed_configs = {
        "federated_noniid_severe":   dict(distribution_type="non_iid", enforce_min_samples=False),
        "federated_noniid_moderate": dict(distribution_type="non_iid", enforce_min_samples=True),
        "federated_iid":             dict(distribution_type="iid",     enforce_min_samples=False),
    }
    for label, kwargs in fed_configs.items():
        logger.info("\n" + "#" * 70 + f"\n#  {label.upper()}\n" + "#" * 70)
        runs, rounds_used = [], []
        for seed in SEEDS:
            r = run_federated_learning(
                seed=seed, results_subdir=f"suite/{label}_seed{seed}", **kwargs
            )
            runs.append(_pick(r["final_metrics"]))
            rounds_used.append(r["total_rounds"])
            logger.info(
                f"  seed {seed}: acc={runs[-1]['accuracy']:.4f} "
                f"(selected round {r['selected_round']}/{r['total_rounds']})"
            )
        suite[label] = _agg(runs)
        suite[label]["rounds_run"] = rounds_used

    # ── 6. Scalability sweep ──────────────────────────────────────────
    logger.info("\n" + "#" * 70 + "\n#  SCALABILITY SWEEP\n" + "#" * 70)
    scal: Dict[str, Any] = {}
    for n_clients in [3, 5, 7, 10]:
        runs, comm = [], []
        for seed in SCALABILITY_SEEDS:
            r = run_federated_learning(
                num_clients=n_clients,
                distribution_type="non_iid",
                enforce_min_samples=True,
                seed=seed,
                results_subdir=f"suite/scal_{n_clients}c_seed{seed}",
            )
            runs.append(_pick(r["final_metrics"]))
            comm.append(r["summary"]["total_communication_bytes"])
        scal[f"clients_{n_clients}"] = _agg(runs)
        scal[f"clients_{n_clients}"]["mean_total_communication_bytes"] = float(np.mean(comm))
        logger.info(
            f"  {n_clients} clients: acc={scal[f'clients_{n_clients}']['accuracy']['mean']:.4f} "
            f"+/- {scal[f'clients_{n_clients}']['accuracy']['std']:.4f}"
        )
    suite["scalability"] = scal

    suite["_meta"] = {
        "seeds": SEEDS,
        "scalability_seeds": SCALABILITY_SEEDS,
        "total_runtime_seconds": time.time() - t0,
    }

    save_json(suite, os.path.join(SUITE_DIR, "suite_results.json"))
    _write_summary_csv(suite)
    logger.info(f"\nSuite complete in {suite['_meta']['total_runtime_seconds']:.1f}s")
    return suite


def _write_summary_csv(suite: Dict[str, Any]) -> None:
    """Flat CSV of every headline number, for verification."""
    path = os.path.join(SUITE_DIR, "summary.csv")
    rows = []

    def add(method, block):
        row = {"method": method, "n_runs": block.get("n_runs")}
        for k in METRIC_KEYS:
            if k in block:
                row[f"{k}_mean"] = round(block[k]["mean"], 4)
                row[f"{k}_std"] = round(block[k]["std"], 4)
        rows.append(row)

    for key in ["centralized", "local_only", "federated_noniid_severe",
                "federated_noniid_moderate", "federated_iid"]:
        if key in suite:
            add(key, suite[key])
    for key, block in suite.get("scalability", {}).items():
        add(f"scalability_{key}", block)

    fieldnames = ["method", "n_runs"] + [
        f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    logger.info(f"Summary CSV written to {path}")


if __name__ == "__main__":
    run_suite()
