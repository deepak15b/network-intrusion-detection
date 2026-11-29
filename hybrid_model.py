import numpy as np

class HybridEnsembleClassifier:
    """
    Production-ready Hybrid Ensemble combining:
    1. Tuned XGBoost (Tree-based Gradient Boosting)
    2. Deep Artificial Neural Network (Supervised Deep Learning)
    3. Deep Autoencoder (Unsupervised Zero-Day Anomaly Detector)
    """
    def __init__(self, xgb_model, ann_model, autoencoder, ae_threshold, ae_scale, weights, anomaly_label=0, normal_label=1):
        self.xgb_model = xgb_model
        self.ann_model = ann_model
        self.autoencoder = autoencoder
        self.ae_threshold = ae_threshold
        self.ae_scale = ae_scale
        self.weights = weights
        self.anomaly_label = anomaly_label
        self.normal_label = normal_label

    def predict_anomaly_proba(self, X):
        p_xgb = self.xgb_model.predict_proba(X)[:, self.anomaly_label]
        p_ann = self.ann_model.predict_proba(X)[:, self.anomaly_label]
        recon = self.autoencoder.predict(X)
        mse = np.mean((X - recon) ** 2, axis=1)
        p_ae = 1.0 / (1.0 + np.exp(-(mse - self.ae_threshold) / self.ae_scale))
        w = self.weights
        return (w[0] * p_xgb) + (w[1] * p_ann) + (w[2] * p_ae)

    def predict(self, X):
        p_anom = self.predict_anomaly_proba(X)
        return np.where(p_anom >= 0.5, self.anomaly_label, self.normal_label)

    def predict_proba(self, X):
        p_anom = self.predict_anomaly_proba(X)
        p_norm = 1.0 - p_anom
        if self.anomaly_label == 0:
            return np.column_stack([p_anom, p_norm])
        else:
            return np.column_stack([p_norm, p_anom])

    def explain_prediction(self, X):
        """
        Returns rich breakdown of individual model votes for real-time dashboard.
        """
        p_xgb = self.xgb_model.predict_proba(X)[:, self.anomaly_label]
        p_ann = self.ann_model.predict_proba(X)[:, self.anomaly_label]
        recon = self.autoencoder.predict(X)
        mse = np.mean((X - recon) ** 2, axis=1)
        p_ae = 1.0 / (1.0 + np.exp(-(mse - self.ae_threshold) / self.ae_scale))
        w = self.weights
        p_ensemble = (w[0] * p_xgb) + (w[1] * p_ann) + (w[2] * p_ae)
        preds = np.where(p_ensemble >= 0.5, self.anomaly_label, self.normal_label)
        
        return {
            "p_ensemble": p_ensemble,
            "p_xgb": p_xgb,
            "p_ann": p_ann,
            "ae_mse": mse,
            "p_ae": p_ae,
            "predictions": preds,
            "weights": self.weights,
            "ae_threshold": self.ae_threshold
        }
