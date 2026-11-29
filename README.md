# Hybrid Network Intrusion Detection System (NIDS)

An enterprise-grade, end-to-end Network Intrusion Detection System powered by Machine Learning and Deep Learning. Features a leak-free tri-model Hybrid Ensemble that unites tree-based gradient boosting, deep artificial neural networks, and an unsupervised autoencoder for zero-day threat detection.

---

## Performance Highlights (Held-Out Test Set)

| Model Stage | Accuracy | Anomaly Precision | Anomaly Recall | Anomaly F1 Score |
|---|---|---|---|---|
| **GridSearchCV Tuned XGBoost** | **98.80%** | **98.68%** | 99.22% | **0.9895** |
| **Hybrid Ensemble (XGB + ANN + Autoencoder)** | 98.69% | 98.42% | **99.30% (Highest)** | 0.9886 |
| **Baseline XGBoost (All 113 Features)** | 98.74% | 98.64% | 99.14% | 0.9889 |
| **RandomizedSearchCV Tuned XGBoost** | 98.67% | 98.57% | 99.10% | 0.9883 |
| **Selected Feature XGBoost (24 Features)** | 98.65% | 98.49% | 99.14% | 0.9882 |
| **Deep ANN (Supervised DL)** | 96.96% | 95.92% | 98.87% | 0.9737 |
| **Deep Autoencoder (Unsupervised DL)** | 68.22% | 88.52% | 50.76% | 0.6452 |

> **Key Cybersecurity Takeaway**: Missing an intrusion (False Negative) is catastrophic. The **Hybrid Ensemble achieves the highest Anomaly Recall (99.30%)**, missing fewer malicious attacks than any solo algorithm, while the **Autoencoder** guards against zero-day exploits unseen during training.

---

## Architecture & Complete Pipeline

1. **Exploratory Data Analysis & Leak-Free Preprocessing**:
   - Cleaned missing values and duplicates.
   - Categorical one-hot encoding and standard scaling fit strictly on training splits.
2. **10-Model Classic ML Benchmarking**:
   - Logistic Regression, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, KNN, Naive Bayes, Linear SVM.
   - All models evaluated with confusion matrices and ranked by Anomaly F1 Score.
3. **Feature Selection**:
   - Ranked using XGBoost importance, pruning the feature space from **113 to 24 critical features (78.8% reduction)** with zero performance degradation.
4. **Hyperparameter Optimization**:
   - **GridSearchCV**: Optimal tree depth, learning rate, and estimators tuned specifically on Anomaly F1.
   - **RandomizedSearchCV**: Broad stochastic search across 10 random distributions.
5. **Deep Learning**:
   - **Supervised Deep ANN**: Multi-Layer Perceptron (Input $\rightarrow$ 128 $\rightarrow$ 64 $\rightarrow$ 32 $\rightarrow$ Output) with Early Stopping.
   - **Unsupervised Deep Autoencoder**: Bottleneck reconstruction (24 $\rightarrow$ 16 $\rightarrow$ 8 $\rightarrow$ 16 $\rightarrow$ 24) trained exclusively on normal traffic for zero-day threat detection via reconstruction MSE.
6. **Tri-Model Hybrid Ensemble**:
   - Optimal validated voting weights: **70% Tuned XGBoost + 15% Deep ANN + 15% Autoencoder**.
   - Zero-leakage nested validation fold for weight optimization before production refit.
7. **Full-Stack Deployment**:
   - **Flask REST API**: Sub-50ms packet classification, confidence scoring, batch log scanning.
   - **React Dashboard**: Live packet inspector with attack presets, telemetry meters, and batch CSV analysis.

---

## Project Structure

```
network-intrusion-detection/
├── data/
│   └── networkintrusion.csv              # Benchmark dataset (22,544 rows, 40 columns)
├── model/
│   ├── final_intrusion_model.pkl        # Production bundle (Hybrid model, preprocessor, selected indices)
│   ├── hybrid_ensemble.pkl               # Hybrid ensemble weights & models
│   ├── gridsearch_xgb.pkl                # Best GridSearchCV model
│   ├── randomsearch_xgb.pkl              # Best RandomizedSearchCV model
│   ├── ann_model.pkl                     # Deep ANN weights
│   ├── autoencoder_model.pkl             # Deep Autoencoder & MSE threshold
│   ├── all_10_confusion_matrices.png     # Visual confusion matrices
│   └── advanced_models_comparison.png    # Final comparative benchmark chart
├── frontend/
│   ├── src/
│   │   ├── App.jsx                       # React cybersecurity dashboard
│   │   ├── index.css                     # Dark-mode telemetry styles
│   │   └── main.jsx                      # App entry point
│   ├── dist/                             # Compiled production bundle
│   ├── package.json
│   └── vite.config.js
├── app.py                                # Flask REST API & Web Server
├── hybrid_model.py                       # HybridEnsembleClassifier implementation
├── main.py                               # Complete 10-step training & validation pipeline
└── requirements.txt                      # Python dependencies
```

---

## Quickstart & How to Run

### 1. Install Dependencies
```bash
# Python dependencies
pip install -r requirements.txt

# Frontend dependencies (already built in frontend/dist)
cd frontend && npm install && npm run build && cd ..
```

### 2. Run the Full Training Pipeline (Steps 1–10)
```bash
python main.py
```
This executes all 10 baseline models, feature selection, GridSearchCV, RandomizedSearchCV, ANN, Autoencoder, and the Hybrid Ensemble, generating all artifacts in `model/`.

### 3. Launch the Web Application (Step 11)
```bash
python app.py
```
Open **`http://localhost:5001`** in your browser. 
The Flask backend directly serves the compiled React dashboard and REST API.

*Alternatively, to run the React app in Vite hot-reload development mode:*
```bash
# Terminal 1: Backend
python app.py

# Terminal 2: Frontend
cd frontend && npm run dev
# Open http://localhost:5173
```

---

## API Endpoints

* **`GET /api/health`**: System health check.
* **`GET /api/model-info`**: Architecture weights, features, and evaluation benchmarks.
* **`GET /api/sample-inputs`**: Realistic test packet presets (Normal FTP, TCP SYN Flood, ICMP Probe).
* **`POST /api/predict`**: Real-time single packet classification and tri-model voting breakdown.
* **`POST /api/predict-batch`**: Batch CSV network capture log upload and threat audit.

