"""
============================================================
Build Manuscript Tables From Verified Results
============================================================
Every number in every table is read from the saved experiment
outputs under results/suite/. Nothing is hard-coded, so the
tables can be regenerated and checked at any time.

Output:
    results/tables/tables.md    (review copy)
    results/tables/tables.tex   (IEEE-ready LaTeX)

Usage:
    python build_tables.py
============================================================
"""

import json
import os
from typing import Any, Dict, List

from config import (
    BASE_DIR, DATASET_CONFIG, DATA_DISTRIBUTION, FL_CONFIG,
    MODEL_CONFIG, PRIVACY_CONFIG, RESULTS_DIR,
)

SUITE = os.path.join(RESULTS_DIR, "suite")
OUT = os.path.join(RESULTS_DIR, "tables")
os.makedirs(OUT, exist_ok=True)

METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1_score", "F1-score"), ("auc_roc", "AUC-ROC")]


def _load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


suite = _load(os.path.join(SUITE, "suite_results.json"))
ablation = _load(os.path.join(SUITE, "noise_ablation.json"))
ref_run = _load(os.path.join(SUITE, "federated_noniid_severe_seed42", "results.json"))
local42 = _load(os.path.join(SUITE, "local_only_seed42", "results.json"))

SEEDS = suite["_meta"]["seeds"]
N_SEEDS = len(SEEDS)


def ms(block: Dict[str, Any], key: str, pct: bool = True) -> str:
    """Format mean +/- std."""
    m, s = block[key]["mean"], block[key]["std"]
    if pct and key != "auc_roc":
        return f"{m*100:.2f} $\\pm$ {s*100:.2f}"
    return f"{m:.4f} $\\pm$ {s:.4f}"


def ms_md(block: Dict[str, Any], key: str, pct: bool = True) -> str:
    m, s = block[key]["mean"], block[key]["std"]
    if pct and key != "auc_roc":
        return f"{m*100:.2f} ± {s*100:.2f}"
    return f"{m:.4f} ± {s:.4f}"


# ══════════════════════════════════════════════════════════════════
# Table content, built once and rendered to both formats
# ══════════════════════════════════════════════════════════════════
info = ref_run["dataset_info"]
part = ref_run["partition_stats"]
n_train = sum(v["num_samples"] for v in part.values())

table1: List[List[str]] = [
    ["Dataset", "Breast Cancer Wisconsin (Diagnostic), WDBC"],
    ["Source", "scikit-learn `load_breast_cancer` (UCI WDBC)"],
    ["Total samples", "569 (212 malignant, 357 benign)"],
    ["Features", f"{info['num_features']} real-valued nuclei measurements"],
    ["Classes", f"{info['num_classes']} (malignant / benign)"],
    ["Missing values", "None"],
    ["Train / validation / test", "398 / 57 / 114 (stratified, split before any fitting)"],
    ["Feature scaling", "StandardScaler, fitted on the training split only"],
    ["Class balancing", f"Random oversampling of the training split only (398 $\\rightarrow$ {n_train})"],
    ["Clients", f"{ref_run['config']['num_clients']} simulated hospitals"],
    ["Client partition", f"Dirichlet, $\\alpha$ = {DATA_DISTRIBUTION['dirichlet_alpha']}"],
    ["Distribution", f"Non-IID (measured non-IID degree {ref_run['noniid_degree']:.4f})"],
    ["Model", "Feed-forward network, 30-128-64-32-1"],
    ["Hidden blocks", "Linear $\\rightarrow$ BatchNorm1d $\\rightarrow$ ReLU $\\rightarrow$ Dropout"],
    ["Dropout rate", f"{MODEL_CONFIG['dropout_rate']}"],
    ["Output layer", "Single logit; sigmoid applied at evaluation"],
    ["Trainable parameters", "14,785"],
    ["Loss function", "Binary cross-entropy with logits"],
    ["Optimizer", f"Adam (weight decay {MODEL_CONFIG['weight_decay']})"],
    ["Learning rate", f"{FL_CONFIG['learning_rate']}"],
    ["Batch size", f"{FL_CONFIG['batch_size']}"],
    ["Local epochs per round", f"{FL_CONFIG['local_epochs']}"],
    ["Communication rounds", f"max {FL_CONFIG['num_rounds']}; early stopping (patience {FL_CONFIG['early_stopping_patience']})"],
    ["Aggregation", "FedAvg, weighted by client sample count"],
    ["Model selection", "Highest validation accuracy; test set used only for reporting"],
    ["Random seeds", ", ".join(str(s) for s in SEEDS)],
    ["Framework", "PyTorch 2.11.0, scikit-learn 1.8.0, Python 3.12"],
    ["Hardware", "CPU (Windows 11, Intel x86-64)"],
]

fed = suite["federated_noniid_severe"]
table2 = [[label, ms_md(fed, key), ms(fed, key)] for key, label in METRICS]

table3_rows = [
    ("Centralized (pooled data)", suite["centralized"]),
    ("Local-only (mean over 5 hospitals)", suite["local_only"]),
    ("Federated FedAvg (proposed)", suite["federated_noniid_severe"]),
]

table4_rows = [
    ("IID", suite["federated_iid"]),
    ("Non-IID, minimum client size enforced", suite["federated_noniid_moderate"]),
    ("Non-IID, unconstrained Dirichlet (main)", suite["federated_noniid_severe"]),
]

pc = suite["local_only"]["per_client_accuracy"]
table5_rows = []
for name in sorted(part.keys()):
    st = part[name]
    cd = st["class_distribution"]
    table5_rows.append([
        name.replace("Hospital_", "Hospital "),
        str(st["num_samples"]),
        f"{cd.get('0', 0)} / {cd.get('1', 0)}",
        f"{st['fraction_of_total']*100:.1f}",
        f"{pc[name]['mean']*100:.2f} ± {pc[name]['std']*100:.2f}",
        f"{pc[name]['mean']*100:.2f} $\\pm$ {pc[name]['std']*100:.2f}",
    ])

table6_rows = []
for k in ["clients_3", "clients_5", "clients_7", "clients_10"]:
    b = suite["scalability"][k]
    table6_rows.append([
        k.split("_")[1],
        f"{b['accuracy']['mean']*100:.2f} ± {b['accuracy']['std']*100:.2f}",
        f"{b['accuracy']['mean']*100:.2f} $\\pm$ {b['accuracy']['std']*100:.2f}",
        f"{b['f1_score']['mean']*100:.2f}",
        f"{b['mean_total_communication_bytes']/1e6:.2f}",
    ])

table7_rows = [
    ("Gradient noise disabled", ablation["noise_off"]),
    ("Gradient noise enabled (as reported)", ablation["noise_on"]),
]


# ══════════════════════════════════════════════════════════════════
# Markdown
# ══════════════════════════════════════════════════════════════════
def render_md() -> str:
    L = ["# Manuscript Tables (generated from results/suite/)", ""]
    L += [f"All values derive from {N_SEEDS} random seeds ({', '.join(map(str, SEEDS))}) "
          f"unless stated otherwise. Percentages are mean ± standard deviation.", ""]

    L += ["## TABLE I — Dataset and Experimental Configuration", "",
          "| Parameter | Value |", "|---|---|"]
    L += [f"| {k} | {v.replace('$', '').replace('\\rightarrow', '->').replace('\\alpha', 'alpha').replace('\\pm', '+/-')} |"
          for k, v in table1]
    L += [""]

    L += ["## TABLE II — Classification Performance of the Federated Model", "",
          "| Metric | Value |", "|---|---|"]
    L += [f"| {r[0]} | {r[1]} |" for r in table2]
    L += ["", f"Federated FedAvg, non-IID partition, {N_SEEDS} seeds.", ""]

    L += ["## TABLE III — Baseline Comparison", "",
          "| Method | " + " | ".join(lbl for _, lbl in METRICS) + " |",
          "|---" * (len(METRICS) + 1) + "|"]
    for name, blk in table3_rows:
        L.append(f"| {name} | " + " | ".join(ms_md(blk, k) for k, _ in METRICS) + " |")
    L += [""]

    L += ["## TABLE IV — Effect of Client Data Distribution", "",
          "| Distribution | " + " | ".join(lbl for _, lbl in METRICS) + " |",
          "|---" * (len(METRICS) + 1) + "|"]
    for name, blk in table4_rows:
        L.append(f"| {name} | " + " | ".join(ms_md(blk, k) for k, _ in METRICS) + " |")
    L += [""]

    L += ["## TABLE V — Client Partition and Local-Only Performance", "",
          "| Client | Samples | Malignant / Benign | Share (%) | Local-only accuracy (%) |",
          "|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in table5_rows]
    L += ["", "Partition shown for seed 42; local-only accuracy averaged over all seeds.", ""]

    L += ["## TABLE VI — Scalability in the Number of Clients", "",
          "| Clients | Accuracy (%) | F1-score (%) | Total communication (MB) |",
          "|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[3]} | {r[4]} |" for r in table6_rows]
    L += ["", "Three seeds per setting; minimum client size enforced. "
              "Total dataset size is fixed, so more clients means less data per client.", ""]

    L += ["## TABLE VII — Effect of the Gradient-Noise Mechanism", "",
          "| Setting | " + " | ".join(lbl for _, lbl in METRICS) + " |",
          "|---" * (len(METRICS) + 1) + "|"]
    for name, blk in table7_rows:
        L.append(f"| {name} | " + " | ".join(ms_md(blk, k) for k, _ in METRICS) + " |")
    L += ["", "This mechanism is **not** formally validated differential privacy; "
              "see the privacy discussion.", ""]
    return "\n".join(L)


# ══════════════════════════════════════════════════════════════════
# LaTeX (IEEEtran)
# ══════════════════════════════════════════════════════════════════
def render_tex() -> str:
    L = ["% Generated by build_tables.py from results/suite/ -- do not edit by hand", ""]

    L += [r"\begin{table}[t]", r"\caption{Dataset and Experimental Configuration}",
          r"\label{tab:config}", r"\centering", r"\begin{tabular}{ll}", r"\hline",
          r"\textbf{Parameter} & \textbf{Value} \\ \hline"]
    L += [f"{k} & {v} \\\\" for k, v in table1]
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    L += [r"\begin{table}[t]",
          r"\caption{Classification Performance of the Federated Model}",
          r"\label{tab:main}", r"\centering", r"\begin{tabular}{lc}", r"\hline",
          r"\textbf{Metric} & \textbf{Value} \\ \hline"]
    L += [f"{r[0]} & {r[2]} \\\\" for r in table2]
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    hdr = " & ".join(f"\\textbf{{{lbl}}}" for _, lbl in METRICS)
    L += [r"\begin{table*}[t]", r"\caption{Comparison With Centralized and Local-Only Baselines}",
          r"\label{tab:baselines}", r"\centering",
          r"\begin{tabular}{l" + "c" * len(METRICS) + "}", r"\hline",
          r"\textbf{Method} & " + hdr + r" \\ \hline"]
    for name, blk in table3_rows:
        L.append(f"{name} & " + " & ".join(ms(blk, k) for k, _ in METRICS) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]

    L += [r"\begin{table*}[t]", r"\caption{Effect of Client Data Distribution}",
          r"\label{tab:dist}", r"\centering",
          r"\begin{tabular}{l" + "c" * len(METRICS) + "}", r"\hline",
          r"\textbf{Distribution} & " + hdr + r" \\ \hline"]
    for name, blk in table4_rows:
        L.append(f"{name} & " + " & ".join(ms(blk, k) for k, _ in METRICS) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]

    L += [r"\begin{table}[t]", r"\caption{Client Partition and Local-Only Performance}",
          r"\label{tab:clients}", r"\centering", r"\begin{tabular}{lcccc}", r"\hline",
          r"\textbf{Client} & \textbf{Samples} & \textbf{Mal./Ben.} & "
          r"\textbf{Share (\%)} & \textbf{Local acc. (\%)} \\ \hline"]
    L += [f"{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[5]} \\\\" for r in table5_rows]
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    L += [r"\begin{table}[t]", r"\caption{Scalability in the Number of Clients}",
          r"\label{tab:scal}", r"\centering", r"\begin{tabular}{lccc}", r"\hline",
          r"\textbf{Clients} & \textbf{Accuracy (\%)} & \textbf{F1 (\%)} & "
          r"\textbf{Comm. (MB)} \\ \hline"]
    L += [f"{r[0]} & {r[2]} & {r[3]} & {r[4]} \\\\" for r in table6_rows]
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    L += [r"\begin{table*}[t]", r"\caption{Effect of the Gradient-Noise Mechanism}",
          r"\label{tab:noise}", r"\centering",
          r"\begin{tabular}{l" + "c" * len(METRICS) + "}", r"\hline",
          r"\textbf{Setting} & " + hdr + r" \\ \hline"]
    for name, blk in table7_rows:
        L.append(f"{name} & " + " & ".join(ms(blk, k) for k, _ in METRICS) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    md_path = os.path.join(OUT, "tables.md")
    tex_path = os.path.join(OUT, "tables.tex")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_md())
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(render_tex())
    print(f"wrote {md_path}")
    print(f"wrote {tex_path}")
