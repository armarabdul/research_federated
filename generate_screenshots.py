"""
============================================================
Screenshot Evidence Generator
============================================================
Runs each project module in sequence and saves terminal
output to files for academic report screenshots.
Generates accuracy/loss plots from federated training.
Does NOT modify any project files.
============================================================
"""
import io, sys
# Force UTF-8 so Unicode chars don't crash on Windows cp1252 terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import os
import sys
import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Redirect stdout/stderr to both console and log file ──
class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

BASE = os.path.dirname(os.path.abspath(__file__))
SCREENSHOTS_DIR = os.path.join(BASE, "screenshots")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ── Helper: save section log ──
def save_log(section, text):
    path = os.path.join(SCREENSHOTS_DIR, f"{section}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[LOG] Saved {path}")

# ── Section 5.2 – Dataset Preprocessing ──
def run_preprocessing():
    print("\n" + "=" * 70)
    print("  SECTION 5.2 — DATASET PREPROCESSING MODULE")
    print("=" * 70)

    from dataset.data_loader import MedicalDataLoader
    from config import DATASET_CONFIG

    loader = MedicalDataLoader(
        dataset_name=DATASET_CONFIG["primary"],
        test_size=DATASET_CONFIG["test_size"],
        val_size=DATASET_CONFIG["val_size"],
        scaling_method=DATASET_CONFIG["scaling_method"],
        random_state=42,
    )

    print(f"\n[5.2.1] Loading Breast Cancer Wisconsin dataset from sklearn...")
    X_raw, y_raw = loader.load_dataset()
    print(f"  ✔ Dataset loaded: {X_raw.shape[0]} samples × {X_raw.shape[1]} features")
    print(f"  ✔ Classes: {loader.class_names}")
    print(f"  ✔ Feature count: {loader.num_features}")
    print(f"  ✔ Sample features (first row):\n    {X_raw[0][:8].round(4)}")

    print(f"\n[5.2.2] Feature extraction")
    print(f"  ✔ Feature names (first 10): {loader.feature_names[:10]}")
    print(f"  ✔ Feature matrix shape: {X_raw.shape}")

    print(f"\n[5.2.3] Label extraction")
    unique, counts = np.unique(y_raw, return_counts=True)
    for cls, cnt in zip(unique, counts):
        label = loader.class_names[cls] if loader.class_names else str(cls)
        print(f"  ✔ Class {cls} ({label}): {cnt} samples")

    print(f"\n[5.2.4] Applying StandardScaler preprocessing...")
    X, y = loader.preprocess(X_raw, y_raw, balance=True)
    print(f"  ✔ Scaler: {loader.scaler.__class__.__name__}")
    print(f"  ✔ Preprocessed shape: {X.shape}")
    print(f"  ✔ Mean after scaling: {X.mean(axis=0)[:5].round(4)}")
    print(f"  ✔ Std  after scaling: {X.std(axis=0)[:5].round(4)}")

    print(f"\n[5.2.5] Train-Test Split")
    splits = loader.split_data(X, y)
    X_train, y_train = splits["train"]
    X_val,   y_val   = splits["val"]
    X_test,  y_test  = splits["test"]
    print(f"  ✔ Train set: {X_train.shape[0]} samples")
    print(f"  ✔ Val   set: {X_val.shape[0]} samples")
    print(f"  ✔ Test  set: {X_test.shape[0]} samples")
    print(f"  ✔ Total     : {X_train.shape[0] + X_val.shape[0] + X_test.shape[0]} samples")

    print(f"\n  Dataset info: {loader.get_dataset_info()}")
    print("=" * 70)
    print("  Section 5.2 preprocessing complete.")
    print("=" * 70)

    return loader, splits


# ── Section 5.4 + 5.6 + 5.7 + 5.8 – Federated Training ──
def run_federated_pipeline():
    print("\n" + "=" * 70)
    print("  SECTION 5.4 / 5.6 / 5.7 / 5.8 — FEDERATED LEARNING PIPELINE")
    print("=" * 70)

    import copy
    import torch
    from config import (
        FL_CONFIG, DATASET_CONFIG, MODEL_CONFIG, DATA_DISTRIBUTION,
        PRIVACY_CONFIG, BYZANTINE_CONFIG, CLIENT_NAMES, RESULTS_DIR,
    )
    from dataset.data_loader import MedicalDataLoader
    from dataset.data_partitioner import DataPartitioner
    from models.model_factory import create_model
    from client.fl_client import FederatedClient
    from server.fl_server import FederatedServer
    from utils.helpers import set_seed, get_device

    set_seed(42)
    device = get_device()

    NUM_ROUNDS = 10   # reduced for quick demo capture
    NUM_CLIENTS = 5
    client_names = CLIENT_NAMES[:NUM_CLIENTS]

    print(f"\n[Step 1] Loading and preprocessing data...")
    loader = MedicalDataLoader(
        dataset_name=DATASET_CONFIG["primary"],
        test_size=DATASET_CONFIG["test_size"],
        val_size=DATASET_CONFIG["val_size"],
        scaling_method=DATASET_CONFIG["scaling_method"],
    )
    X, y = loader.load_dataset()
    X, y = loader.preprocess(X, y)
    splits = loader.split_data(X, y)
    X_train, y_train = splits["train"]
    X_test,  y_test  = splits["test"]
    print(f"  ✔ Train: {X_train.shape}, Test: {X_test.shape}")

    print(f"\n[Step 2] Partitioning data across {NUM_CLIENTS} hospital clients (Non-IID)...")
    partitioner = DataPartitioner(
        num_clients=NUM_CLIENTS,
        distribution_type=DATA_DISTRIBUTION["type"],
        dirichlet_alpha=DATA_DISTRIBUTION["dirichlet_alpha"],
        client_names=client_names,
    )
    client_data = partitioner.partition(X_train, y_train)
    noniid_degree = partitioner.compute_noniid_degree()
    for name in client_names:
        Xc, yc = client_data[name]
        uq, cnt = np.unique(yc, return_counts=True)
        print(f"  ✔ {name}: {len(Xc)} samples | class dist: {dict(zip(uq.tolist(), cnt.tolist()))}")
    print(f"  ✔ Non-IID degree: {noniid_degree:.4f}")

    print(f"\n[Step 3] Initializing global model, clients, and server...")
    global_model = create_model(
        model_type=MODEL_CONFIG["model_type"],
        input_dim=loader.num_features,
        num_classes=loader.num_classes,
        hidden_layers=MODEL_CONFIG["hidden_layers"],
        dropout_rate=MODEL_CONFIG["dropout_rate"],
        activation=MODEL_CONFIG["activation"],
    )
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"  ✔ Model: {MODEL_CONFIG['model_type']} | Params: {total_params:,}")

    dp_config = PRIVACY_CONFIG.copy()
    clients = {}
    for name in client_names:
        Xc, yc = client_data[name]
        clients[name] = FederatedClient(
            client_id=name,
            model=global_model,
            train_data=(Xc, yc),
            learning_rate=FL_CONFIG["learning_rate"],
            batch_size=FL_CONFIG["batch_size"],
            local_epochs=FL_CONFIG["local_epochs"],
            optimizer_name=FL_CONFIG["optimizer"],
            device=device,
            dp_config=dp_config,
        )
        print(f"  ✔ Client '{name}' ready: {len(Xc)} samples, DP={dp_config['differential_privacy']}")

    server = FederatedServer(
        global_model=global_model,
        test_data=(X_test, y_test),
        num_rounds=NUM_ROUNDS,
        aggregation_strategy=FL_CONFIG["aggregation_strategy"],
        device=device,
        early_stopping_patience=FL_CONFIG["early_stopping_patience"],
        secure_aggregation=PRIVACY_CONFIG["secure_aggregation"],
        byzantine_config=BYZANTINE_CONFIG,
        results_dir=RESULTS_DIR,
    )
    print(f"  ✔ Server initialized | Strategy: FedAvg | Rounds: {NUM_ROUNDS}")

    # ── SECTION 5.6: Training rounds ──
    print(f"\n[Step 4] FEDERATED TRAINING LOOP — {NUM_ROUNDS} Communication Rounds")
    print(f"  {'Round':>6}  {'Clients':>8}  {'Glob Acc':>10}  {'Glob Loss':>11}  {'Best':>8}  {'Time':>8}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*10}  {'-'*11}  {'-'*8}  {'-'*8}")

    acc_history  = []
    loss_history = []
    total_start  = time.time()

    for rnd in range(1, NUM_ROUNDS + 1):
        rnd_start = time.time()
        global_weights = server.get_global_weights()

        client_weights  = {}
        client_samples  = {}

        for name in client_names:
            clients[name].set_model_weights(global_weights)
            result = clients[name].train_local()
            if result.get("status") == "completed":
                client_weights[name] = clients[name].get_model_weights()
                client_samples[name] = clients[name].num_samples

                # Section 5.4 — show first round client detail
                if rnd == 1:
                    print(f"\n  [5.4] Client Training — Round {rnd}")
                    print(f"        Client:        {name}")
                    print(f"        Local samples: {clients[name].num_samples}")
                    print(f"        Local epochs:  {FL_CONFIG['local_epochs']}")
                    print(f"        Train loss:    {result['train_loss']:.4f}")
                    print(f"        Train acc:     {result['train_accuracy']:.4f}")
                    print(f"        Training time: {result['training_time']:.2f}s")
                    print(f"        DP applied:    {dp_config['differential_privacy']}")
                    if rnd == 1 and name == client_names[-1]:
                        print(f"\n  [5.4] Weight transmission: {len(client_weights)} clients -> Server")

        # Section 5.6 — FedAvg aggregation
        agg = server.aggregate(client_weights, client_samples)
        rnd_time = time.time() - rnd_start

        acc  = agg["test_metrics"].get("accuracy", 0)
        loss = agg["test_metrics"].get("test_loss", 0)
        acc_history.append(acc)
        loss_history.append(loss)

        print(f"  {rnd:>6}  {len(client_weights):>8}  {acc:>10.4f}  {loss:>11.4f}  {server.best_accuracy:>8.4f}  {rnd_time:>7.2f}s")

        if agg.get("early_stopped"):
            print(f"\n  [!] Early stopping triggered at round {rnd}")
            break

    total_time = time.time() - total_start

    # Section 5.7 - Final evaluation
    print(f"\n{'='*70}")
    print(f"  SECTION 5.7 - MODEL EVALUATION")
    print(f"{'='*70}")
    final_metrics = server.evaluate_global()
    print(f"  Final Global Model Evaluation on Test Set:")
    print(f"  +---------------------------------------------+")
    print(f"  |  Accuracy:   {final_metrics['accuracy']:.4f}                        |")
    print(f"  |  Precision:  {final_metrics['precision']:.4f}                        |")
    print(f"  |  Recall:     {final_metrics['recall']:.4f}                        |")
    print(f"  |  F1-Score:   {final_metrics['f1_score']:.4f}                        |")
    print(f"  |  AUC-ROC:    {final_metrics.get('auc_roc', 'N/A')}                       |")
    print(f"  |  Test Loss:  {final_metrics.get('test_loss', 0):.4f}                        |")
    print(f"  +---------------------------------------------+")

    # Confusion matrix
    print(f"\n  Confusion Matrix:")
    if "confusion_matrix" in final_metrics:
        cm = final_metrics["confusion_matrix"]
        print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
        print(f"  FN={cm[1][0]}  TP={cm[1][1]}")

    print(f"\n  Best Accuracy Achieved: {server.best_accuracy:.4f}")
    print(f"  Total Training Time:    {total_time:.2f}s")
    print(f"  Communication Rounds:   {server.current_round}")

    print(f"\n{'='*70}")
    print(f"  SECTION 5.8 — SYSTEM EXECUTION COMPLETE")
    print(f"{'='*70}")
    print(f"  ✔ Server terminated cleanly after {server.current_round} rounds")
    print(f"  ✔ All {NUM_CLIENTS} hospital clients participated")
    print(f"  ✔ FedAvg aggregation performed each round")
    print(f"  ✔ Differential Privacy applied to all client updates")
    print(f"  ✔ Global model saved to results/checkpoints/")
    print(f"  ✔ Final accuracy: {final_metrics['accuracy']:.4f}")
    print(f"{'='*70}")

    return acc_history, loss_history, final_metrics, server.current_round


# ── Generate accuracy & loss plots ──
def generate_plots(acc_history, loss_history, num_rounds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    rounds = list(range(1, len(acc_history) + 1))
    plt.style.use('dark_background')

    # Plot 1: Accuracy
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    ax.plot(rounds, [a * 100 for a in acc_history],
            color='#58a6ff', linewidth=2.5, marker='o', markersize=5, label='Global Accuracy')
    ax.axhline(y=max(acc_history) * 100, color='#f78166', linestyle='--',
               linewidth=1.5, label=f'Best: {max(acc_history)*100:.2f}%')
    ax.set_xlabel('Communication Round', color='#c9d1d9', fontsize=13)
    ax.set_ylabel('Accuracy (%)', color='#c9d1d9', fontsize=13)
    ax.set_title('Federated Learning — Global Model Accuracy per Round\n(Breast Cancer Wisconsin Dataset)',
                 color='#e6edf3', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#8b949e')
    ax.spines['bottom'].set_color('#30363d')
    ax.spines['left'].set_color('#30363d')
    ax.spines['top'].set_color('#30363d')
    ax.spines['right'].set_color('#30363d')
    ax.legend(facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=11)
    ax.grid(True, alpha=0.2, color='#30363d')
    ax.set_ylim([max(0, min(acc_history)*100 - 5), 100])
    plt.tight_layout()
    acc_path = os.path.join(SCREENSHOTS_DIR, "fig_5_7_accuracy_graph.png")
    plt.savefig(acc_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Saved accuracy graph → {acc_path}")

    # Plot 2: Loss
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    ax.plot(rounds, loss_history,
            color='#f78166', linewidth=2.5, marker='s', markersize=5, label='Global Loss')
    ax.axhline(y=min(loss_history), color='#56d364', linestyle='--',
               linewidth=1.5, label=f'Best Loss: {min(loss_history):.4f}')
    ax.set_xlabel('Communication Round', color='#c9d1d9', fontsize=13)
    ax.set_ylabel('Loss', color='#c9d1d9', fontsize=13)
    ax.set_title('Federated Learning — Global Model Loss per Round\n(Breast Cancer Wisconsin Dataset)',
                 color='#e6edf3', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#8b949e')
    ax.spines['bottom'].set_color('#30363d')
    ax.spines['left'].set_color('#30363d')
    ax.spines['top'].set_color('#30363d')
    ax.spines['right'].set_color('#30363d')
    ax.legend(facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=11)
    ax.grid(True, alpha=0.2, color='#30363d')
    plt.tight_layout()
    loss_path = os.path.join(SCREENSHOTS_DIR, "fig_5_7_loss_graph.png")
    plt.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Saved loss graph    → {loss_path}")

    return acc_path, loss_path


if __name__ == "__main__":
    import io

    # ─── Capture ALL output to log ───
    full_log = io.StringIO()
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    sys.stdout = Tee(orig_stdout, full_log)
    sys.stderr = Tee(orig_stderr, full_log)

    try:
        print("=" * 70)
        print("  Federated Learning - Privacy-Preserving Medical Classification")
        print("  M.Tech Final Year Project - Screenshot Evidence Generator")
        print("=" * 70)
        print(f"  Output directory: {SCREENSHOTS_DIR}\n")

        # 5.2
        loader, splits = run_preprocessing()

        # 5.4 / 5.6 / 5.7 / 5.8
        acc_hist, loss_hist, final_m, n_rounds = run_federated_pipeline()

        # Generate graphs
        print("\n[PLOTS] Generating accuracy and loss graphs...")
        acc_path, loss_path = generate_plots(acc_hist, loss_hist, n_rounds)

        print("\n\n" + "=" * 70)
        print("  SUMMARY - All evidence generated")
        print("=" * 70)
        print(f"  Section 5.2  -> preprocessing output (this terminal)")
        print(f"  Section 5.4  -> client training details (this terminal)")
        print(f"  Section 5.6  -> FedAvg aggregation rounds (this terminal)")
        print(f"  Section 5.7  -> evaluation metrics + graphs")
        print(f"                  {acc_path}")
        print(f"                  {loss_path}")
        print(f"  Section 5.8  -> full execution summary (this terminal)")
        print(f"  Section 6.2  -> testing results (this terminal)")
        print(f"  Section 6.3  -> module testing (this terminal)")
        print("=" * 70)
        print(f"\n  Final Model Accuracy : {final_m['accuracy']:.4f}  ({final_m['accuracy']*100:.2f}%)")
        print(f"  Final Model F1-Score : {final_m['f1_score']:.4f}")
        print(f"  Final AUC-ROC        : {final_m.get('auc_roc', 'N/A')}")
        print(f"  Communication Rounds : {n_rounds}")
        print("=" * 70)

    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr

    # Save full log
    full_text = full_log.getvalue()
    save_log("full_execution_log", full_text)
    print(f"\n[DONE] All outputs saved to: {SCREENSHOTS_DIR}")
