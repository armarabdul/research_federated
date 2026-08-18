"""
============================================================
Publication Figures (IEEE two-column)
============================================================
Generates every figure used in the manuscript:

  Fig. 1  Federated learning architecture
  Fig. 2  Federated learning workflow
  Fig. 3  Global model accuracy vs communication rounds
  Fig. 4  Loss vs communication rounds
  Fig. 5  Baseline comparison (centralized / local-only / federated)
  Fig. 6  Per-hospital data distribution

Figures 1 and 2 are schematic diagrams. Figures 3-6 are drawn
exclusively from the saved experiment results - no values are
hard-coded here.

Output: PDF (vector, for the manuscript) + PNG (600 dpi preview)
into  figures/

Usage:
    python make_paper_figures.py
============================================================
"""

import csv
import glob
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import BASE_DIR, RESULTS_DIR

FIG_DIR = os.path.join(BASE_DIR, "figures")
SUITE_DIR = os.path.join(RESULTS_DIR, "suite")
os.makedirs(FIG_DIR, exist_ok=True)

# IEEE column widths (inches)
COL_W = 3.5
FULL_W = 7.16

# Colour scheme: consistent across all figures
C_SERVER = "#1f4e79"      # dark blue  - server / global model
C_DOWN = "#1f77b4"        # blue       - server -> client (global model broadcast)
C_UP = "#d1495b"          # red        - client -> server (local update upload)
C_HOSP = "#e8f1f8"        # light blue - hospital boxes
C_HOSP_EDGE = "#1f4e79"
C_FED = "#1f77b4"
C_CEN = "#2a9d8f"
C_LOC = "#e9c46a"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def _save(fig, name: str) -> None:
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        path = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(path, **kw)
    plt.close(fig)
    print(f"  wrote {name}.pdf / {name}.png")


# ══════════════════════════════════════════════════════════════════
# Figure 1 - Architecture
# ══════════════════════════════════════════════════════════════════
def figure1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(FULL_W, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # ── Central server ──
    server = FancyBboxPatch(
        (3.4, 4.75), 3.2, 1.1,
        boxstyle="round,pad=0.08", linewidth=1.6,
        edgecolor=C_SERVER, facecolor="#dce9f5",
    )
    ax.add_patch(server)
    ax.text(5.0, 5.53, "Central Aggregation Server",
            ha="center", va="center", fontsize=10, fontweight="bold", color=C_SERVER)
    ax.text(5.0, 5.24, "FedAvg parameter aggregation",
            ha="center", va="center", fontsize=8.5, color=C_SERVER)
    ax.text(5.0, 4.97, "stores no patient records",
            ha="center", va="center", fontsize=8, style="italic", color="#444444")

    # ── Hospital clients ──
    names = ["Hospital A", "Hospital B", "Hospital C", "Hospital D", "Hospital E"]
    xs = np.linspace(0.75, 8.15, len(names))
    w, h = 1.55, 1.35
    # Arrow endpoints fan out from the server box edge so that every link is
    # visibly anchored to the server rather than floating in space.
    srv_l, srv_r, srv_b = 3.4, 6.6, 4.75
    anchors = np.linspace(srv_l + 0.30, srv_r - 0.30, len(names))
    for x, name, ax_srv in zip(xs, names, anchors):
        box = FancyBboxPatch(
            (x, 0.75), w, h,
            boxstyle="round,pad=0.06", linewidth=1.3,
            edgecolor=C_HOSP_EDGE, facecolor=C_HOSP,
        )
        ax.add_patch(box)
        cx = x + w / 2
        ax.text(cx, 1.83, name, ha="center", va="center",
                fontsize=9, fontweight="bold", color=C_SERVER)
        ax.text(cx, 1.50, "local model", ha="center", va="center", fontsize=7.8)
        ax.text(cx, 1.24, "training", ha="center", va="center", fontsize=7.8)
        ax.text(cx, 0.96, "patient data\nstays local", ha="center", va="center",
                fontsize=7.2, style="italic", color="#7a2233")

        # Two clearly separated arrows per client, anchored on the server box
        ax.add_patch(FancyArrowPatch(
            (ax_srv - 0.09, srv_b - 0.02), (cx - 0.30, 2.16),
            arrowstyle="-|>", mutation_scale=11,
            linewidth=1.4, color=C_DOWN, shrinkA=0, shrinkB=0,
        ))
        ax.add_patch(FancyArrowPatch(
            (cx + 0.30, 2.16), (ax_srv + 0.09, srv_b - 0.02),
            arrowstyle="-|>", mutation_scale=11,
            linewidth=1.4, color=C_UP, linestyle=(0, (4, 2)), shrinkA=0, shrinkB=0,
        ))

    # ── Explicit legend: this is what the blue line means ──
    down = plt.Line2D([], [], color=C_DOWN, linewidth=1.8,
                      label=r"Downlink (blue, solid): global model parameters $w_t$")
    up = plt.Line2D([], [], color=C_UP, linewidth=1.8, linestyle=(0, (4, 2)),
                    label=r"Uplink (red, dashed): local model updates $w_t^{\,k}$")
    ax.legend(handles=[down, up], loc="upper center",
              bbox_to_anchor=(0.5, 0.135), ncol=2, frameon=True,
              fancybox=False, edgecolor="#999999", handlelength=2.6)

    _save(fig, "fig1_architecture")


# ══════════════════════════════════════════════════════════════════
# Figure 2 - Workflow
# ══════════════════════════════════════════════════════════════════
def figure2_workflow() -> None:
    fig, ax = plt.subplots(figsize=(FULL_W, 2.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.30, 2.70)
    ax.axis("off")

    steps = [
        ("1. Data\npreprocessing", "#eef3f8"),
        ("2. Partition to\nhospital clients", "#eef3f8"),
        ("3. Local training\nat each client", C_HOSP),
        ("4. FedAvg\naggregation\n(server)", "#dce9f5"),
        ("5. Updated\nglobal model", "#dce9f5"),
        ("6. Final\nevaluation", "#eaf5ef"),
    ]
    w, h, y = 1.42, 1.02, 1.42
    xs = np.linspace(0.28, 8.30, len(steps))

    for i, ((label, colour), x) in enumerate(zip(steps, xs)):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06", linewidth=1.3,
            edgecolor=C_HOSP_EDGE, facecolor=colour,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.3)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.02, y + h / 2), (xs[i + 1] - 0.02, y + h / 2),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.5, color=C_SERVER,
            ))

    # Feedback loop: steps 5 -> 3, routed *below* the row so it crosses no box
    x_from = xs[4] + w / 2
    x_to = xs[2] + w / 2
    y_loop = 0.92
    ax.plot([x_from, x_from], [y, y_loop], color=C_UP,
            linewidth=1.5, linestyle=(0, (4, 2)), zorder=1)
    ax.plot([x_from, x_to], [y_loop, y_loop], color=C_UP,
            linewidth=1.5, linestyle=(0, (4, 2)), zorder=1)
    ax.add_patch(FancyArrowPatch(
        (x_to, y_loop), (x_to, y - 0.01),
        arrowstyle="-|>", mutation_scale=12, linewidth=1.5,
        color=C_UP, linestyle=(0, (4, 2)), shrinkA=0, shrinkB=0,
    ))
    ax.text((x_from + x_to) / 2, y_loop - 0.20,
            "next communication round (repeat until convergence)",
            ha="center", va="top", fontsize=8.2, color=C_UP)

    _save(fig, "fig2_workflow")


# ══════════════════════════════════════════════════════════════════
# Result loading helpers
# ══════════════════════════════════════════════════════════════════
def _load_round_histories(pattern: str) -> Dict[str, np.ndarray]:
    """Load per-seed round_history.csv files into padded arrays."""
    files = sorted(glob.glob(os.path.join(SUITE_DIR, pattern, "round_history.csv")))
    if not files:
        raise FileNotFoundError(f"No round_history.csv under {SUITE_DIR}/{pattern}")

    per_seed: List[Dict[str, List[float]]] = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        d: Dict[str, List[float]] = {}
        for key in rows[0]:
            d[key] = [float(r[key]) if r[key] not in ("", "None") else np.nan for r in rows]
        per_seed.append(d)

    max_len = max(len(d["round"]) for d in per_seed)
    out: Dict[str, np.ndarray] = {}
    for key in per_seed[0]:
        arr = np.full((len(per_seed), max_len), np.nan)
        for i, d in enumerate(per_seed):
            arr[i, :len(d[key])] = d[key]
        out[key] = arr
    out["_n_seeds"] = len(per_seed)
    out["_lengths"] = np.array([len(d["round"]) for d in per_seed])
    return out


def _mark_full_seed_range(ax, lengths):
    """Mark the round after which some seeds have already early-stopped."""
    m = int(np.min(lengths))
    if m < int(np.max(lengths)):
        # Dark enough to survive greyscale printing: the manuscript text
        # refers explicitly to this marker, so it must be visible.
        ax.axvline(m, color="#444444", linewidth=1.0, linestyle=(0, (2, 2)), zorder=4)
        ax.annotate(
            f"all {len(lengths)} seeds\nup to r{m}",
            xy=(m, 0.62), xycoords=("data", "axes fraction"),
            xytext=(-4, 0), textcoords="offset points",
            fontsize=6.4, color="#333333", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                      edgecolor="#999999", linewidth=0.5, alpha=0.92),
        )
    return m


def _band(ax, x, arr, colour, label, linestyle="-"):
    """Mean line with +/-1 std band across seeds."""
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0, ddof=0)
    ax.plot(x, mean, color=colour, linewidth=1.6, label=label, linestyle=linestyle)
    ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.16, linewidth=0)
    return mean


# ══════════════════════════════════════════════════════════════════
# Figures 3 & 4 - Convergence
# ══════════════════════════════════════════════════════════════════
def figures_convergence() -> None:
    h = _load_round_histories("federated_noniid_severe_seed*")
    x = np.arange(1, h["round"].shape[1] + 1)
    n = h["_n_seeds"]

    # ── Fig 3: accuracy ──
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    _band(ax, x, h["test_accuracy"], C_FED, "Test accuracy")
    _band(ax, x, h["val_accuracy"], "#8d99ae", "Validation accuracy", linestyle="--")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(1, x[-1])
    ax.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="#bbbbbb")
    ax.text(0.02, 0.04, f"mean $\\pm$ 1 s.d., {n} seeds",
            transform=ax.transAxes, fontsize=7, color="#555555")
    _mark_full_seed_range(ax, h["_lengths"])
    _save(fig, "fig3_accuracy_vs_rounds")

    # ── Fig 4: loss ──
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    _band(ax, x, h["train_loss"], "#e76f51", "Mean local training loss")
    _band(ax, x, h["test_loss"], C_FED, "Global test loss", linestyle="--")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Binary cross-entropy loss")
    ax.set_xlim(1, x[-1])
    ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#bbbbbb")
    ax.text(0.02, 0.90, f"mean $\\pm$ 1 s.d., {n} seeds",
            transform=ax.transAxes, fontsize=7, color="#555555")
    _mark_full_seed_range(ax, h["_lengths"])
    _save(fig, "fig4_loss_vs_rounds")

    # ── Combined two-panel version (full column width) ──
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6))
    _band(axes[0], x, h["test_accuracy"], C_FED, "Test accuracy")
    _band(axes[0], x, h["val_accuracy"], "#8d99ae", "Validation accuracy", linestyle="--")
    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xlim(1, x[-1])
    axes[0].legend(loc="lower right", frameon=True, fancybox=False, edgecolor="#bbbbbb")
    axes[0].set_title("(a) Accuracy", fontsize=9)
    _mark_full_seed_range(axes[0], h["_lengths"])

    _band(axes[1], x, h["train_loss"], "#e76f51", "Mean local training loss")
    _band(axes[1], x, h["test_loss"], C_FED, "Global test loss", linestyle="--")
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("Binary cross-entropy loss")
    axes[1].set_xlim(1, x[-1])
    axes[1].legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#bbbbbb")
    axes[1].set_title("(b) Loss", fontsize=9)
    _mark_full_seed_range(axes[1], h["_lengths"])

    fig.tight_layout()
    _save(fig, "fig3_4_convergence_combined")


# ══════════════════════════════════════════════════════════════════
# Figure 5 - Baseline comparison
# ══════════════════════════════════════════════════════════════════
def figure5_baselines() -> None:
    with open(os.path.join(SUITE_DIR, "suite_results.json"), encoding="utf-8") as f:
        suite = json.load(f)

    methods = [
        ("Centralized", "centralized", C_CEN),
        ("Local-only\n(mean of clients)", "local_only", C_LOC),
        ("Federated\n(FedAvg)", "federated_noniid_severe", C_FED),
    ]
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"),
               ("recall", "Recall"), ("f1_score", "F1-score"), ("auc_roc", "AUC-ROC")]

    fig, ax = plt.subplots(figsize=(FULL_W, 2.9))
    n_m, n_g = len(metrics), len(methods)
    width = 0.26
    idx = np.arange(n_m)

    for i, (label, key, colour) in enumerate(methods):
        means = [suite[key][m]["mean"] for m, _ in metrics]
        stds = [suite[key][m]["std"] for m, _ in metrics]
        pos = idx + (i - (n_g - 1) / 2) * width
        ax.bar(pos, means, width, yerr=stds, capsize=2.5, label=label,
               color=colour, edgecolor="#333333", linewidth=0.5,
               error_kw={"linewidth": 0.9})
        for p, m, sd in zip(pos, means, stds):
            ax.text(p, m + sd + 0.006, f"{m:.3f}", ha="center", va="bottom",
                    fontsize=6.4, rotation=90)

    ax.set_xticks(idx)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Score")
    ax.set_ylim(0.80, 1.055)
    # Legend above the axes so it never covers a bar
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
              frameon=False, columnspacing=1.6, handlelength=1.4)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig5_baseline_comparison")


# ══════════════════════════════════════════════════════════════════
# Figure 6 - Client data distribution
# ══════════════════════════════════════════════════════════════════
def figure6_distribution() -> None:
    path = os.path.join(SUITE_DIR, "federated_noniid_severe_seed42", "results.json")
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    stats = res["partition_stats"]

    names = list(stats.keys())
    malignant = [stats[n]["class_distribution"].get("0", 0) for n in names]
    benign = [stats[n]["class_distribution"].get("1", 0) for n in names]

    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    idx = np.arange(len(names))
    ax.bar(idx, malignant, 0.62, label="Malignant", color="#d1495b",
           edgecolor="#333333", linewidth=0.5)
    ax.bar(idx, benign, 0.62, bottom=malignant, label="Benign", color="#1f77b4",
           edgecolor="#333333", linewidth=0.5)

    for i, (m, b) in enumerate(zip(malignant, benign)):
        ax.text(i, m + b + 6, str(m + b), ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(idx)
    ax.set_xticklabels([n.replace("Hospital_", "") for n in names])
    ax.set_xlabel("Simulated hospital client")
    ax.set_ylabel("Training samples")
    ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="#bbbbbb")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig6_client_distribution")


if __name__ == "__main__":
    print("Generating publication figures ...")
    figure1_architecture()
    figure2_workflow()
    figures_convergence()
    figure5_baselines()
    figure6_distribution()
    print(f"\nAll figures written to {FIG_DIR}")
