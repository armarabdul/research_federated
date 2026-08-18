"""
============================================================
Federated Learning-Based Privacy-Preserving Medical Data Classification
============================================================
Global Configuration File
============================================================
This file contains all configurable hyperparameters, paths, and 
settings for the federated learning system. Modify these values
to run different experiments.
"""

import os

# ============================================================
# Project Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models", "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Create directories if they don't exist
for d in [DATASET_DIR, MODELS_DIR, RESULTS_DIR, GRAPHS_DIR, REPORTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_CONFIG = {
    "primary": "breast_cancer",       # breast_cancer | heart_disease | diabetes
    "test_size": 0.2,
    "val_size": 0.1,
    "random_state": 42,
    "scaling_method": "standard",     # standard | minmax | robust
}

# ============================================================
# Federated Learning Configuration
# ============================================================
FL_CONFIG = {
    "num_clients": 5,                 # Number of hospital clients
    "num_rounds": 50,                 # Communication rounds
    "local_epochs": 5,                # Local training epochs per round
    "batch_size": 32,
    "learning_rate": 0.001,
    "optimizer": "adam",              # adam | sgd | rmsprop
    "aggregation_strategy": "fedavg", # fedavg | fedprox | scaffold
    "min_fit_clients": 3,            # Minimum clients for training
    "min_available_clients": 5,
    "client_fraction": 1.0,          # Fraction of clients per round
    "dynamic_participation": True,    # Enable dynamic client participation
    "early_stopping_patience": 10,
    "early_stopping_min_delta": 0.001,
}

# ============================================================
# Client Names (Simulated Hospitals)
# ============================================================
CLIENT_NAMES = [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C",
    "Hospital_D",
    "Hospital_E",
]

# ============================================================
# Data Distribution Configuration
# ============================================================
DATA_DISTRIBUTION = {
    "type": "non_iid",                # iid | non_iid | dirichlet
    "dirichlet_alpha": 0.5,           # Controls non-IID degree (lower = more non-IID)
    "min_samples_per_client": 20,
    "enforce_min_samples": False,   # True -> redraw Dirichlet until every client has min samples
    "class_imbalance_ratios": {       # Per-client class distribution skew
        "Hospital_A": [0.8, 0.2],
        "Hospital_B": [0.2, 0.8],
        "Hospital_C": [0.5, 0.5],
        "Hospital_D": [0.7, 0.3],
        "Hospital_E": [0.3, 0.7],
    },
}

# ============================================================
# Model Configuration
# ============================================================
MODEL_CONFIG = {
    "model_type": "neural_network",    # neural_network | logistic_regression | cnn
    "hidden_layers": [128, 64, 32],
    "dropout_rate": 0.3,
    "activation": "relu",
    "output_activation": "sigmoid",    # sigmoid for binary, softmax for multi
    "weight_decay": 1e-5,
    "lr_scheduler": "cosine",          # cosine | step | plateau | none
    "lr_scheduler_params": {
        "step_size": 10,
        "gamma": 0.5,
        "T_max": 50,
        "min_lr": 1e-6,
    },
}

# ============================================================
# Privacy Configuration
# ============================================================
PRIVACY_CONFIG = {
    "differential_privacy": True,
    "dp_epsilon": 1.0,                 # Privacy budget (lower = more private)
    "dp_delta": 1e-5,
    "dp_max_grad_norm": 1.0,           # Gradient clipping norm
    "noise_multiplier": 0.1,           # Gaussian noise multiplier
    "secure_aggregation": True,
    "gradient_clipping": True,
    "clip_norm": 1.0,
}

# ============================================================
# Byzantine Client Detection
# ============================================================
BYZANTINE_CONFIG = {
    "enabled": True,
    "detection_method": "krum",        # krum | trimmed_mean | median
    "num_byzantine_clients": 0,        # Number of malicious clients (for simulation)
    "attack_type": "noise",            # noise | sign_flip | label_flip
    "attack_strength": 0.5,
}

# ============================================================
# Communication Configuration
# ============================================================
COMMUNICATION_CONFIG = {
    "compression": True,
    "compression_method": "top_k",     # top_k | random_k | quantization
    "compression_ratio": 0.1,          # Keep top 10% of gradients
    "quantization_bits": 8,
    "track_communication_cost": True,
}

# ============================================================
# Evaluation Configuration
# ============================================================
EVALUATION_CONFIG = {
    "metrics": ["accuracy", "precision", "recall", "f1", "auc_roc"],
    "confusion_matrix": True,
    "communication_cost": True,
    "training_time": True,
    "privacy_score": True,
    "explainability": True,            # SHAP/LIME
    "save_results": True,
    "result_format": "json",           # json | csv
}

# ============================================================
# Visualization Configuration
# ============================================================
VIZ_CONFIG = {
    "plot_style": "seaborn-v0_8-darkgrid",
    "figure_dpi": 150,
    "figure_size": (10, 6),
    "color_palette": "viridis",
    "save_format": "png",             # png | pdf | svg
    "interactive_plots": True,         # Plotly interactive
}

# ============================================================
# Dashboard Configuration
# ============================================================
DASHBOARD_CONFIG = {
    "host": "127.0.0.1",
    "port": 5000,
    "debug": True,
    "secret_key": "fl-medical-classification-2024",
}

# ============================================================
# Experiment Configurations
# ============================================================
EXPERIMENTS = {
    "federated_vs_centralized": True,
    "varying_clients": [2, 3, 5, 7, 10],
    "iid_vs_noniid": True,
    "varying_rounds": [10, 20, 30, 50, 100],
    "noisy_clients": True,
    "privacy_accuracy_tradeoff": True,
    "scalability_analysis": True,
    "epsilon_values": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
}

# ============================================================
# Logging Configuration
# ============================================================
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": os.path.join(LOGS_DIR, "training.log"),
    "console": True,
}
