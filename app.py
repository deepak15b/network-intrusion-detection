import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

warnings.filterwarnings("ignore")

# Ensure HybridEnsembleClassifier is resolvable for unpickling
from hybrid_model import HybridEnsembleClassifier
sys.modules["__main__"].HybridEnsembleClassifier = HybridEnsembleClassifier

FRONTEND_DIST = os.path.join(os.path.dirname(__file__), "frontend", "dist")

app = Flask(
    __name__,
    static_folder=os.path.join(FRONTEND_DIST, "assets") if os.path.exists(FRONTEND_DIST) else None,
    static_url_path="/assets"
)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "final_intrusion_model.pkl")
STATS_PATH = os.path.join(os.path.dirname(__file__), "model", "hybrid_ensemble_results.json")
ADVANCED_STATS_PATH = os.path.join(os.path.dirname(__file__), "model", "gridsearch_results.json")

print(f"Loading intrusion detection model from {MODEL_PATH}...")
bundle = joblib.load(MODEL_PATH)

hybrid_model = bundle["hybrid_model"]
preprocessor = bundle["preprocessor"]
label_encoder = bundle["label_encoder"]
selected_indices = bundle["selected_indices"]
selected_features = bundle["selected_features"]
best_xgb = bundle.get("best_xgb")
ann_model = bundle.get("ann_model")
autoencoder = bundle.get("autoencoder")
ae_threshold = bundle.get("ae_threshold")
ae_scale = bundle.get("ae_scale")

# Expected raw input columns from preprocessor
categorical_cols = list(preprocessor.transformers_[0][2])
numerical_cols = list(preprocessor.transformers_[1][2])
all_feature_cols = categorical_cols + numerical_cols

print(f"Model loaded successfully! Selected {len(selected_features)} features.")

# Sample presets from real dataset for one-click testing
SAMPLE_PRESETS = [
    {
        "id": "normal_ftp",
        "name": "Normal FTP Data Transfer",
        "category": "Benign / Normal",
        "description": "Legitimate file transfer traffic with SF flag and high service continuity.",
        "payload": {
            "duration": 2, "protocol_type": "tcp", "service": "ftp_data", "flag": "SF",
            "src_bytes": 12983.0, "dst_bytes": 0.0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0, "root_shell": 0,
            "num_root": 0, "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 1.0, "srv_count": 1.0,
            "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 134, "dst_host_srv_count": 86, "dst_host_same_srv_rate": 0.61,
            "dst_host_diff_srv_rate": 0.04, "dst_host_same_src_port_rate": 0.61,
            "dst_host_srv_diff_host_rate": 0.02, "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0
        }
    },
    {
        "id": "tcp_syn_flood",
        "name": "TCP SYN Flood / Port Rejection Attack",
        "category": "DoS Attack (Anomaly)",
        "description": "Massive packet burst (count=229) with REJ flag, 100% rejection rate, private service.",
        "payload": {
            "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "REJ",
            "src_bytes": 0.0, "dst_bytes": 0.0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0, "root_shell": 0,
            "num_root": 0, "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 229.0, "srv_count": 10.0,
            "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 1.0, "srv_rerror_rate": 1.0,
            "same_srv_rate": 0.04, "diff_srv_rate": 0.06, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255, "dst_host_srv_count": 10, "dst_host_same_srv_rate": 0.04,
            "dst_host_diff_srv_rate": 0.06, "dst_host_same_src_port_rate": 0.0,
            "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 1.0, "dst_host_srv_rerror_rate": 1.0
        }
    },
    {
        "id": "icmp_smurf_probe",
        "name": "ICMP Echo Broadcast Probe (Smurf/Scan)",
        "category": "Probe / Zero-Day (Anomaly)",
        "description": "High frequency ICMP eco_i broadcast ping across varying destination hosts.",
        "payload": {
            "duration": 0, "protocol_type": "icmp", "service": "eco_i", "flag": "SF",
            "src_bytes": 20.0, "dst_bytes": 0.0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0, "root_shell": 0,
            "num_root": 0, "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 1.0, "srv_count": 65.0,
            "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 1.0,
            "dst_host_count": 3, "dst_host_srv_count": 57, "dst_host_same_srv_rate": 1.0,
            "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 1.0,
            "dst_host_srv_diff_host_rate": 0.28, "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0
        }
    }
]

def preprocess_payload(df_input):
    """Fills missing columns and applies the fitted preprocessor pipeline."""
    for col in categorical_cols:
        if col not in df_input.columns:
            df_input[col] = "other"
        else:
            df_input[col] = df_input[col].fillna("other").astype(str)

    for col in numerical_cols:
        if col not in df_input.columns:
            df_input[col] = 0.0
        else:
            df_input[col] = pd.to_numeric(df_input[col], errors="coerce").fillna(0.0)

    # Order columns exactly as preprocessor expects
    df_ordered = df_input[all_feature_cols]
    transformed = preprocessor.transform(df_ordered)
    selected = transformed[:, selected_indices]
    return selected

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "system": "Hybrid Network Intrusion Detection Engine",
        "version": "2.0.0",
        "models_active": ["Tuned XGBoost", "Deep ANN", "Deep Autoencoder"]
    })

@app.route("/api/model-info", methods=["GET"])
def get_model_info():
    stats = {}
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r") as f:
            stats = json.load(f)

    return jsonify({
        "architecture": "Tri-Model Weighted Hybrid Ensemble",
        "weights": {
            "xgboost": 0.70,
            "deep_ann": 0.15,
            "autoencoder": 0.15
        },
        "features": {
            "raw_count": len(all_feature_cols),
            "processed_count": 113,
            "selected_count": len(selected_features),
            "selected_names": selected_features
        },
        "benchmarks": stats,
        "autoencoder_threshold": ae_threshold
    })

@app.route("/api/sample-inputs", methods=["GET"])
def get_sample_inputs():
    return jsonify({"presets": SAMPLE_PRESETS})

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No JSON payload provided"}), 400

        # Handle either a single packet dictionary or wrapped payload
        packet = data.get("packet", data)
        df_input = pd.DataFrame([packet])

        X_sel = preprocess_payload(df_input)

        # Call explain_prediction from HybridEnsembleClassifier
        explanation = hybrid_model.explain_prediction(X_sel)

        p_ensemble = float(explanation["p_ensemble"][0])
        p_xgb = float(explanation["p_xgb"][0])
        p_ann = float(explanation["p_ann"][0])
        ae_mse = float(explanation["ae_mse"][0])
        p_ae = float(explanation["p_ae"][0])
        pred_label_id = int(explanation["predictions"][0])

        is_anomaly = bool(pred_label_id == hybrid_model.anomaly_label)
        result_label = "anomaly" if is_anomaly else "normal"
        confidence = p_ensemble if is_anomaly else (1.0 - p_ensemble)

        # Threat severity level
        if not is_anomaly:
            severity = "SAFE"
        elif confidence >= 0.90:
            severity = "CRITICAL"
        elif confidence >= 0.75:
            severity = "HIGH"
        else:
            severity = "SUSPICIOUS"

        return jsonify({
            "success": True,
            "prediction": result_label,
            "is_anomaly": is_anomaly,
            "confidence_percentage": round(confidence * 100, 2),
            "severity": severity,
            "ensemble_anomaly_score": round(p_ensemble, 4),
            "breakdown": {
                "xgboost": {
                    "anomaly_probability": round(p_xgb, 4),
                    "weight": 0.70,
                    "weighted_contribution": round(0.70 * p_xgb, 4)
                },
                "deep_ann": {
                    "anomaly_probability": round(p_ann, 4),
                    "weight": 0.15,
                    "weighted_contribution": round(0.15 * p_ann, 4)
                },
                "deep_autoencoder": {
                    "anomaly_probability": round(p_ae, 4),
                    "reconstruction_mse": round(ae_mse, 4),
                    "threshold": round(ae_threshold, 4),
                    "weight": 0.15,
                    "weighted_contribution": round(0.15 * p_ae, 4)
                }
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Please upload a CSV file."}), 400

        file = request.files["file"]
        if not file.filename.endswith(".csv"):
            return jsonify({"error": "Only CSV files are supported."}), 400

        df_batch = pd.read_csv(file)
        if len(df_batch) > 1000:
            df_batch = df_batch.head(1000)

        # Drop ground-truth column if present
        actual_labels = None
        if "class" in df_batch.columns:
            actual_labels = df_batch["class"].tolist()
            df_features = df_batch.drop(columns=["class"])
        else:
            df_features = df_batch.copy()

        X_sel = preprocess_payload(df_features)
        explanation = hybrid_model.explain_prediction(X_sel)

        p_ensemble = explanation["p_ensemble"]
        pred_ids = explanation["predictions"]

        anomalies_count = int(np.sum(pred_ids == hybrid_model.anomaly_label))
        normal_count = int(len(pred_ids) - anomalies_count)

        records = []
        limit = min(25, len(pred_ids))
        for i in range(limit):
            is_anom = bool(pred_ids[i] == hybrid_model.anomaly_label)
            conf = float(p_ensemble[i] if is_anom else (1.0 - p_ensemble[i]))
            rec = {
                "packet_index": i + 1,
                "prediction": "anomaly" if is_anom else "normal",
                "is_anomaly": is_anom,
                "confidence": round(conf * 100, 1),
                "xgb_prob": round(float(explanation["p_xgb"][i]), 3),
                "ann_prob": round(float(explanation["p_ann"][i]), 3),
                "ae_mse": round(float(explanation["ae_mse"][i]), 3)
            }
            if actual_labels:
                rec["ground_truth"] = actual_labels[i]
                rec["is_correct"] = bool(rec["prediction"] == actual_labels[i])
            records.append(rec)

        return jsonify({
            "success": True,
            "total_packets": len(df_features),
            "anomalies_detected": anomalies_count,
            "normal_packets": normal_count,
            "threat_rate_percentage": round((anomalies_count / len(df_features)) * 100, 2),
            "sample_results": records
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    if path.startswith("api/"):
        return jsonify({"error": "API route not found"}), 404
        
    target_file = os.path.join(FRONTEND_DIST, path)
    if path != "" and os.path.exists(target_file):
        return send_from_directory(FRONTEND_DIST, path)
    elif os.path.exists(os.path.join(FRONTEND_DIST, "index.html")):
        return send_from_directory(FRONTEND_DIST, "index.html")
    else:
        return jsonify({
            "status": "online",
            "message": "NIDS Flask API running. React build not found in frontend/dist."
        })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting Flask NIDS Server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)

