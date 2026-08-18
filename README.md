# Federated Learning-Based Privacy-Preserving Medical Data Classification

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0+-000000?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **M.Tech Final Year Project** — A production-grade, research-oriented federated learning system that enables multiple hospitals to collaboratively train a global machine learning model for medical data classification **without sharing raw patient data**.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Experiments](#experiments)
- [Dashboard](#dashboard)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [References](#references)

---

## 🎯 Project Overview

This project implements a **Federated Learning (FL)** framework for privacy-preserving medical data classification. In real-world healthcare, hospitals cannot share patient records due to privacy regulations (HIPAA, GDPR). Federated Learning solves this by enabling collaborative model training where only model parameters — not raw data — are exchanged.

### Problem Statement

Traditional centralized machine learning requires aggregating sensitive medical data in one location, creating privacy risks and regulatory violations. This project addresses this challenge through distributed learning with differential privacy guarantees.

### Objectives

1. Implement a federated learning architecture with multiple simulated hospital clients
2. Apply differential privacy mechanisms to protect patient data
3. Achieve classification accuracy comparable to centralized learning
4. Analyze the privacy-accuracy tradeoff across different configurations
5. Provide a visual dashboard for monitoring and demonstration

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **FedAvg Aggregation** | Weighted averaging of client model parameters |
| **Non-IID Data Simulation** | Dirichlet-based heterogeneous data partitioning |
| **Differential Privacy** | Gradient clipping + Gaussian noise injection |
| **Secure Aggregation** | Simulated masked weight transmission |
| **Byzantine Detection** | Krum, Trimmed Mean, and Median filtering |
| **Dynamic Participation** | Clients can join/leave across rounds |
| **Early Stopping** | Automatic training termination on convergence |
| **Model Explainability** | SHAP/gradient-based feature importance |
| **Interactive Dashboard** | Real-time charts with Plotly.js |
| **Communication Compression** | Top-K gradient sparsification |
| **Multiple Datasets** | Breast Cancer, Heart Disease, Diabetes |
| **Experiment Suite** | IID vs Non-IID, varying clients, privacy tradeoff |

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     CENTRAL SERVER                           │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │  Global Model  │  FedAvg Aggregation  │  Evaluation     │ │
│  │  Management    │  Byzantine Detection │  Metrics        │ │
│  └─────────────────────────────────────────────────────────┘ │
│                          ▲  │                                │
│                          │  ▼                                │
│     ┌─────── Encrypted Weight Exchange ───────┐             │
│     │                                         │             │
├─────┼─────────────────────────────────────────┼─────────────┤
│     ▼                                         ▼             │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐       │
│  │Hospital A│  │Hospital B│  │Hospital C│  │Hospital D│ ...  │
│  │(Non-IID) │  │(Non-IID) │  │(Non-IID) │  │(Non-IID) │     │
│  │Local Data│  │Local Data│  │Local Data│  │Local Data│      │
│  │DP + Train│  │DP + Train│  │DP + Train│  │DP + Train│     │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘       │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
project/
│
├── client/                    # Federated client module
│   ├── __init__.py
│   └── fl_client.py           # Hospital client implementation
│
├── server/                    # Federated server module
│   ├── __init__.py
│   └── fl_server.py           # Central aggregation server
│
├── dataset/                   # Data loading & partitioning
│   ├── __init__.py
│   ├── data_loader.py         # Medical dataset loader
│   └── data_partitioner.py    # IID/Non-IID partitioning
│
├── models/                    # ML model architectures
│   ├── __init__.py
│   ├── neural_network.py      # Deep neural network
│   ├── logistic_regression.py # Baseline model
│   ├── model_factory.py       # Model creation factory
│   └── checkpoints/           # Saved model weights
│
├── privacy/                   # Privacy preservation
│   ├── __init__.py
│   ├── differential_privacy.py
│   ├── secure_aggregation.py
│   └── byzantine_detection.py
│
├── utils/                     # Utility modules
│   ├── __init__.py
│   ├── logger.py              # Logging utility
│   ├── helpers.py             # Helper functions
│   ├── metrics.py             # Metrics tracking
│   ├── visualization.py       # Plot generation
│   └── explainability.py      # SHAP analysis
│
├── dashboard/                 # Web dashboard
│   ├── app.py                 # Flask application
│   └── templates/
│       └── index.html         # Dashboard UI
│
├── results/                   # Experiment results (generated)
├── graphs/                    # Visualization outputs (generated)
├── logs/                      # Training logs (generated)
├── reports/                   # Research documents
│
├── config.py                  # Global configuration
├── train.py                   # Master training script
├── centralized.py             # Centralized baseline
├── federated.py               # Federated training
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Multi-service orchestration
├── .gitignore
└── README.md                  # This file
```

---

## 🚀 Installation

### Prerequisites

- Python 3.10+
- pip
- (Optional) Docker & Docker Compose
- (Optional) CUDA-capable GPU

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/fl-medical-classification.git
cd fl-medical-classification

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import flask; print(f'Flask: {flask.__version__}')"
```

### Docker Setup (Alternative)

```bash
docker-compose up --build
```

---

## 💻 Usage

### Run Complete Pipeline

```bash
# Run all experiments (centralized + federated + comparisons + visualization)
python train.py --mode all
```

### Run Individual Components

```bash
# Centralized baseline only
python train.py --mode centralized

# Federated learning only
python train.py --mode federated

# Comparison experiments only
python train.py --mode experiments

# Generate visualizations from saved results
python train.py --mode visualize
```

### Launch Dashboard

```bash
python dashboard/app.py
# Open browser: http://127.0.0.1:5000
```

### Configuration

All hyperparameters are centralized in `config.py`:

```python
# Key configuration options:
FL_CONFIG = {
    "num_clients": 5,           # Number of hospital clients
    "num_rounds": 50,           # Communication rounds
    "local_epochs": 5,          # Local training epochs
    "learning_rate": 0.001,     # Learning rate
}

PRIVACY_CONFIG = {
    "differential_privacy": True,
    "dp_epsilon": 1.0,          # Privacy budget
    "noise_multiplier": 0.1,    # Noise level
}
```

---

## 🔬 Experiments

| Experiment | Description |
|-----------|-------------|
| Federated vs Centralized | Compare accuracy, F1, training time |
| IID vs Non-IID | Impact of data heterogeneity |
| Varying Clients (2-10) | Scalability analysis |
| Privacy-Accuracy Tradeoff | Different ε values |
| Noisy Clients | Impact of Byzantine participants |
| Communication Rounds | Convergence analysis |

---

## 📊 Dashboard

The Flask-based dashboard provides:

- **Real-time metrics** — Global accuracy, F1 score, training rounds
- **Training curves** — Interactive Plotly.js charts
- **Client status table** — Per-hospital data and performance
- **Privacy indicators** — ε consumption, privacy score
- **Communication cost** — Per-round and cumulative bandwidth
- **Federated vs Centralized** — Side-by-side comparison

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Framework | PyTorch 2.0+ |
| FL Framework | Custom (FedAvg) |
| Privacy | Custom DP + Opacus |
| Dashboard | Flask + Plotly.js |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP, Gradient-based |
| Containerization | Docker |

---

## 📝 References

1. McMahan, B. et al. "Communication-Efficient Learning of Deep Networks from Decentralized Data." AISTATS, 2017.
2. Dwork, C. and Roth, A. "The Algorithmic Foundations of Differential Privacy." Foundations and Trends in Theoretical Computer Science, 2014.
3. Bonawitz, K. et al. "Practical Secure Aggregation for Privacy-Preserving Machine Learning." ACM CCS, 2017.
4. Li, T. et al. "Federated Learning: Challenges, Methods, and Future Directions." IEEE SPM, 2020.
5. Kairouz, P. et al. "Advances and Open Problems in Federated Learning." Foundations and Trends in ML, 2021.

---

## 📄 License

This project is developed for academic purposes as part of an M.Tech thesis.

---

*Developed as M.Tech Final Year Project — Federated Learning for Healthcare AI*
