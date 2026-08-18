"""
============================================================
Flask Dashboard - Federated Learning Visualization
============================================================
Professional web dashboard displaying:
  - Hospital client status
  - Training progress
  - Global model metrics
  - Round-wise aggregation results
  - Privacy indicators
  - Real-time charts
============================================================
"""

import json
import os
import sys
from datetime import datetime

from flask import Flask, render_template, jsonify, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, GRAPHS_DIR, DASHBOARD_CONFIG

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)
app.secret_key = DASHBOARD_CONFIG["secret_key"]


def load_results(subdir: str, filename: str = "results.json") -> dict:
    """Load results JSON from the results directory."""
    filepath = os.path.join(RESULTS_DIR, subdir, filename)
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            return json.load(f)
    return {}


@app.route("/")
def index():
    """Main dashboard page."""
    return render_template("index.html")


@app.route("/api/federated-results")
def get_federated_results():
    """API endpoint for federated learning results."""
    results = load_results("federated")
    return jsonify(results)


@app.route("/api/centralized-results")
def get_centralized_results():
    """API endpoint for centralized learning results."""
    results = load_results("centralized")
    return jsonify(results)


@app.route("/api/metrics")
def get_metrics():
    """API endpoint for detailed metrics."""
    metrics = load_results("federated", "metrics.json")
    return jsonify(metrics)


@app.route("/api/comparison")
def get_comparison():
    """API endpoint comparing federated vs centralized."""
    fed = load_results("federated")
    cent = load_results("centralized")
    
    comparison = {
        "federated": {
            "accuracy": fed.get("final_metrics", {}).get("accuracy", 0),
            "f1_score": fed.get("final_metrics", {}).get("f1_score", 0),
            "precision": fed.get("final_metrics", {}).get("precision", 0),
            "recall": fed.get("final_metrics", {}).get("recall", 0),
            "auc_roc": fed.get("final_metrics", {}).get("auc_roc", 0),
            "best_accuracy": fed.get("best_accuracy", 0),
            "total_rounds": fed.get("total_rounds", 0),
            "total_time": fed.get("total_time", 0),
        },
        "centralized": {
            "accuracy": cent.get("test_metrics", {}).get("accuracy", 0),
            "f1_score": cent.get("test_metrics", {}).get("f1_score", 0),
            "precision": cent.get("test_metrics", {}).get("precision", 0),
            "recall": cent.get("test_metrics", {}).get("recall", 0),
            "auc_roc": cent.get("test_metrics", {}).get("auc_roc", 0),
            "training_time": cent.get("training_time", 0),
        },
    }
    return jsonify(comparison)


@app.route("/api/clients")
def get_client_info():
    """API endpoint for client/hospital information."""
    fed = load_results("federated")
    partition_stats = fed.get("partition_stats", {})
    
    metrics = load_results("federated", "metrics.json")
    client_metrics = metrics.get("client_metrics", {})
    
    clients = []
    for name, stats in partition_stats.items():
        client_data = {
            "name": name,
            "num_samples": stats.get("num_samples", 0),
            "class_distribution": stats.get("class_distribution", {}),
            "fraction": stats.get("fraction_of_total", 0),
            "status": "active",
        }
        
        # Add latest accuracy if available
        if name in client_metrics and client_metrics[name]:
            latest = client_metrics[name][-1]
            client_data["latest_accuracy"] = latest.get("accuracy", 0)
            client_data["latest_loss"] = latest.get("loss", 0)
        
        clients.append(client_data)
    
    return jsonify(clients)


@app.route("/api/privacy")
def get_privacy_info():
    """API endpoint for privacy metrics."""
    metrics = load_results("federated", "metrics.json")
    privacy = metrics.get("privacy_metrics", [])
    return jsonify(privacy)


@app.route("/api/communication")
def get_communication_info():
    """API endpoint for communication cost data."""
    metrics = load_results("federated", "metrics.json")
    comm = metrics.get("communication_costs", [])
    return jsonify(comm)


@app.route("/graphs/<path:filename>")
def serve_graph(filename):
    """Serve generated graph images."""
    return send_from_directory(GRAPHS_DIR, filename)


@app.route("/api/summary")
def get_summary():
    """API endpoint for complete experiment summary."""
    fed = load_results("federated")
    cent = load_results("centralized")
    
    summary = {
        "project_title": "Federated Learning-Based Privacy-Preserving Medical Data Classification",
        "dataset": fed.get("dataset_info", {}).get("name", "Unknown"),
        "timestamp": datetime.now().isoformat(),
        "federated": {
            "best_accuracy": fed.get("best_accuracy", 0),
            "total_rounds": fed.get("total_rounds", 0),
            "num_clients": fed.get("config", {}).get("num_clients", 0),
            "distribution": fed.get("config", {}).get("distribution_type", ""),
            "dp_enabled": fed.get("config", {}).get("dp_enabled", False),
        },
        "centralized": {
            "accuracy": cent.get("test_metrics", {}).get("accuracy", 0),
            "epochs": cent.get("num_epochs", 0),
        },
        "graphs_available": os.listdir(GRAPHS_DIR) if os.path.exists(GRAPHS_DIR) else [],
    }
    return jsonify(summary)


if __name__ == "__main__":
    app.run(
        host=DASHBOARD_CONFIG["host"],
        port=DASHBOARD_CONFIG["port"],
        debug=DASHBOARD_CONFIG["debug"],
    )
