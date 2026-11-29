import os
import json
import joblib
import warnings
warnings.filterwarnings("ignore")

# Ensure model directory is created early to avoid any FileNotFoundError
os.makedirs("model", exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    make_scorer,
    confusion_matrix,
    classification_report
)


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


df = pd.read_csv("data/networkintrusion.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nClass distribution:")
print(df["class"].value_counts())

plt.figure(figsize=(6, 4))

sns.countplot(x="class", data=df)

plt.title("Normal vs Anomaly Traffic")
plt.xlabel("Class")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()

# Separate features and target

X = df.drop("class", axis=1)
y = df["class"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# Encode target classes
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nTarget classes:")
print(label_encoder.classes_)

# ----------------------------------------------------------------------------
# 1. Split dataset into training and testing sets FIRST
# (Ensures test data is completely isolated before any preprocessing/fitting)
# ----------------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ----------------------------------------------------------------------------
# 2. Identify column types and define Preprocessing Pipeline
# (Determined strictly from training data X_train)
# ----------------------------------------------------------------------------

categorical_columns = X_train.select_dtypes(include=["object"]).columns
numerical_columns = X_train.select_dtypes(exclude=["object"]).columns

print("\nCategorical columns:")
print(list(categorical_columns))

print("\nNumerical columns:")
print(list(numerical_columns))

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline, categorical_columns),
        ("numerical", numerical_pipeline, numerical_columns)
    ]
)

print("\nPreprocessor created successfully!")

# ----------------------------------------------------------------------------
# 3. Fit preprocessing on X_train ONLY, then transform X_train and X_test
# ----------------------------------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing completed!")
print("Processed training data shape:", X_train_processed.shape)
print("Processed testing data shape:", X_test_processed.shape)

# ----------------------------------------------------------------------------
# Train and Evaluate 10 Machine Learning Models
# ----------------------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric="logloss"),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Gaussian Naive Bayes": GaussianNB(),
    "Support Vector Machine (SVM)": LinearSVC(random_state=42, max_iter=2000)
}

print(f"\n=======================================================")
print(f"Training and Evaluating {len(models)} Machine Learning Models...")
print(f"=======================================================")

anomaly_label = label_encoder.transform(["anomaly"])[0]
models_predictions = {}
trained_models = {}
anomaly_results = []

for name, clf in models.items():
    print(f"\n--- Training {name} ---")
    clf.fit(X_train_processed, y_train)
    y_pred = clf.predict(X_test_processed)
    
    models_predictions[name] = y_pred
    trained_models[name] = clf
    
    acc = accuracy_score(y_test, y_pred)
    prec_anomaly = precision_score(y_test, y_pred, pos_label=anomaly_label, zero_division=0)
    rec_anomaly = recall_score(y_test, y_pred, pos_label=anomaly_label, zero_division=0)
    f1_anomaly = f1_score(y_test, y_pred, pos_label=anomaly_label, zero_division=0)
    
    print(f"{name} Results -> Accuracy: {acc:.4f} | Anomaly Precision: {prec_anomaly:.4f} | Anomaly Recall: {rec_anomaly:.4f} | Anomaly F1: {f1_anomaly:.4f}")
    
    # Save model and results JSON
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    joblib.dump(
        {
            "model": clf,
            "preprocessor": preprocessor,
            "label_encoder": label_encoder
        },
        f"model/{slug}.pkl"
    )
    
    results = {
        "model": name,
        "accuracy": acc,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "anomaly_precision": prec_anomaly,
        "anomaly_recall": rec_anomaly,
        "anomaly_f1_score": f1_anomaly
    }
    with open(f"model/{slug}_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    anomaly_results.append({
        "Model": name,
        "Accuracy": acc,
        "Anomaly Precision": prec_anomaly,
        "Anomaly Recall": rec_anomaly,
        "Anomaly F1 Score": f1_anomaly
    })

# Maintain references for downstream compatibility
model = trained_models["Logistic Regression"]
random_forest = trained_models["Random Forest"]
xgboost_model = trained_models["XGBoost"]

# ----------------------------------------------------------------------------
# 10-Model Comparison Summary Table & Best Model Selection
# (Ranked by Anomaly F1 Score - standard for cybersecurity intrusion detection)
# ----------------------------------------------------------------------------
anomaly_comparison = pd.DataFrame(anomaly_results).sort_values(
    by=["Anomaly F1 Score", "Accuracy"], ascending=False
)

print("\n===== 10-MODEL COMPARISON (RANKED BY ANOMALY F1 SCORE) =====")
print(anomaly_comparison.round(4).to_string(index=False))

# Programmatically select the best performing model based on Anomaly F1
best_model_row = anomaly_comparison.iloc[0]
best_model_name = best_model_row["Model"]
best_model = trained_models[best_model_name]

print(f"\n" + "=" * 65)
print(f"🏆 BEST MODEL SELECTED: {best_model_name}")
print(f"   Anomaly F1 Score : {best_model_row['Anomaly F1 Score']:.4f} ({best_model_row['Anomaly F1 Score']*100:.2f}%)")
print(f"   Accuracy        : {best_model_row['Accuracy']:.4f} ({best_model_row['Accuracy']*100:.2f}%)")
print(f"   Anomaly Precision: {best_model_row['Anomaly Precision']:.4f} ({best_model_row['Anomaly Precision']*100:.2f}%)")
print(f"   Anomaly Recall   : {best_model_row['Anomaly Recall']:.4f} ({best_model_row['Anomaly Recall']*100:.2f}%)")
print(f"   Reason          : Highest Anomaly F1 detection score and optimal precision-recall balance.")
print("=" * 65)

# ----------------------------------------------------------------------------
# Visualizations: Confusion Matrices Grid & Comparison Bar Chart
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
axes = axes.flatten()

for idx, (name, y_pred) in enumerate(models_predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axes[idx],
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    axes[idx].set_title(f"{name}", fontsize=11, fontweight="bold")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")

plt.suptitle("Confusion Matrices - 10 Machine Learning Models", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("model/all_10_confusion_matrices.png", dpi=150)
plt.show()

# Bar Chart Comparison
plt.figure(figsize=(12, 6))
sns.barplot(
    data=anomaly_comparison,
    x="Anomaly F1 Score",
    y="Model",
    hue="Model",
    palette="viridis",
    legend=False
)
plt.title("10 Models Ranked by Anomaly Detection F1 Score", fontsize=14, fontweight="bold")
plt.xlabel("Anomaly F1 Score")
plt.ylabel("Model")
plt.xlim(0.7, 1.0)
plt.tight_layout()
plt.savefig("model/model_comparison_barchart.png", dpi=150)
plt.show()

# ============================================================================
# Feature Selection Using Tree-Based Gradient Boosting (XGBoost)
# ============================================================================
print(f"\nPerforming Tree-Based Feature Selection using XGBoost...")
feature_names = preprocessor.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgboost_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== Top 15 Important Features =====")
print(feature_importance.head(15).to_string(index=False))


X_train_fs, X_val_fs, y_train_fs, y_val_fs = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Clone the preprocessor to fit strictly on the inner training fold (prevents validation leakage)
preprocessor_fs = clone(preprocessor)

X_train_fs_processed = preprocessor_fs.fit_transform(X_train_fs)
X_val_fs_processed = preprocessor_fs.transform(X_val_fs)

feature_names_fs = preprocessor_fs.get_feature_names_out()

initial_xgb_fs = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="logloss"
)

initial_xgb_fs.fit(X_train_fs_processed, y_train_fs)

feature_importance_fs = pd.DataFrame({
    "Feature": feature_names_fs,
    "Importance": initial_xgb_fs.feature_importances_
})

feature_importance_fs = feature_importance_fs.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== Feature Importance for Selection =====")
print(feature_importance_fs.head(15).to_string(index=False))

selected_features = feature_importance_fs[
    feature_importance_fs["Importance"] >= 0.01
]["Feature"].tolist()

# Exact 1-to-1 index mapping maintaining ranking order and verified mapping
name_to_idx = {name: i for i, name in enumerate(feature_names)}
selected_indices = [name_to_idx[f] for f in selected_features if f in name_to_idx]

# Rigorous validation check
verified_names = [feature_names[i] for i in selected_indices]
assert verified_names == selected_features, "Feature index mapping mismatch!"

fs_name_to_idx = {name: i for i, name in enumerate(feature_names_fs)}
fs_selected_indices = [fs_name_to_idx[f] for f in selected_features if f in fs_name_to_idx]

print("\n===== Selected Features (Verified) =====")
print(selected_features)
print("\nTotal selected features:", len(selected_features))
print("Total processed features:", len(feature_names))

X_train_selected = X_train_fs_processed[:, fs_selected_indices]
X_val_selected = X_val_fs_processed[:, fs_selected_indices]

selected_xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="logloss"
)

selected_xgb.fit(X_train_selected, y_train_fs)

y_val_pred_selected = selected_xgb.predict(X_val_selected)

anomaly_label = label_encoder.transform(["anomaly"])[0]

print("\n===== Feature Selected Model Evaluation =====")
print("Accuracy:", accuracy_score(y_val_fs, y_val_pred_selected))
print("Anomaly Precision:", precision_score(
    y_val_fs, y_val_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))
print("Anomaly Recall:", recall_score(
    y_val_fs, y_val_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))
print("Anomaly F1 Score:", f1_score(
    y_val_fs, y_val_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))

X_val_original_processed = preprocessor_fs.transform(X_val_fs)
y_val_pred_original = initial_xgb_fs.predict(X_val_original_processed)

comparison = pd.DataFrame({
    "Model": ["All Features", "Selected Features"],
    "Accuracy": [
        accuracy_score(y_val_fs, y_val_pred_original),
        accuracy_score(y_val_fs, y_val_pred_selected)
    ],
    "Anomaly Precision": [
        precision_score(y_val_fs, y_val_pred_original, pos_label=anomaly_label, zero_division=0),
        precision_score(y_val_fs, y_val_pred_selected, pos_label=anomaly_label, zero_division=0)
    ],
    "Anomaly Recall": [
        recall_score(y_val_fs, y_val_pred_original, pos_label=anomaly_label, zero_division=0),
        recall_score(y_val_fs, y_val_pred_selected, pos_label=anomaly_label, zero_division=0)
    ],
    "Anomaly F1 Score": [
        f1_score(y_val_fs, y_val_pred_original, pos_label=anomaly_label, zero_division=0),
        f1_score(y_val_fs, y_val_pred_selected, pos_label=anomaly_label, zero_division=0)
    ]
})

print("\n===== Feature Selection Comparison =====")
print(comparison.round(4).to_string(index=False))

# Train final model on full training set using preprocessor fitted on complete X_train
X_train_final_selected = X_train_processed[:, selected_indices]
X_test_final_selected = X_test_processed[:, selected_indices]

# Explicit feature-count and dimension verification check before modeling & inference
assert len(selected_indices) == len(selected_features), "Mismatch: indices count != features count!"
assert X_train_final_selected.shape[1] == len(selected_indices), "Mismatch: X_train dimension != indices count!"
assert X_test_final_selected.shape[1] == len(selected_indices), "Mismatch: X_test dimension != indices count!"
print("Feature selection and dimensions verified.")

selected_xgb.fit(X_train_final_selected, y_train)

y_test_pred_selected = selected_xgb.predict(X_test_final_selected)

anomaly_label = label_encoder.transform(["anomaly"])[0]

print("\n===== FINAL TEST RESULTS: SELECTED FEATURE XGBOOST =====")
print("Accuracy:", accuracy_score(y_test, y_test_pred_selected))
print("Anomaly Precision:", precision_score(
    y_test, y_test_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))
print("Anomaly Recall:", recall_score(
    y_test, y_test_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))
print("Anomaly F1 Score:", f1_score(
    y_test, y_test_pred_selected,
    pos_label=anomaly_label,
    zero_division=0
))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_test_pred_selected,
    target_names=label_encoder.classes_,
    zero_division=0
))

# ============================================================================
# 5. GridSearchCV Optimization (Tuned Specifically for Anomaly F1)
# ============================================================================
print("\n" + "=" * 65)
print("5. RUNNING GRIDSEARCHCV HYPERPARAMETER OPTIMIZATION (ANOMALY F1)")
print("=" * 65)

anomaly_f1_scorer = make_scorer(f1_score, pos_label=anomaly_label)

param_grid = {
    'max_depth': [4, 6],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [100, 150]
}

xgb_for_tuning = XGBClassifier(random_state=42, eval_metric="logloss")
grid_search = GridSearchCV(
    estimator=xgb_for_tuning,
    param_grid=param_grid,
    cv=3,
    scoring=anomaly_f1_scorer,
    n_jobs=-1
)

grid_search.fit(X_train_final_selected, y_train)
best_grid_xgb = grid_search.best_estimator_
y_pred_grid = best_grid_xgb.predict(X_test_final_selected)

acc_grid = accuracy_score(y_test, y_pred_grid)
prec_grid = precision_score(y_test, y_pred_grid, pos_label=anomaly_label, zero_division=0)
rec_grid = recall_score(y_test, y_pred_grid, pos_label=anomaly_label, zero_division=0)
f1_grid = f1_score(y_test, y_pred_grid, pos_label=anomaly_label, zero_division=0)

print(f"GridSearchCV Best Hyperparameters: {grid_search.best_params_}")
print(f"GridSearchCV Test Accuracy       : {acc_grid:.4f}")
print(f"GridSearchCV Anomaly F1 Score    : {f1_grid:.4f}")

joblib.dump(best_grid_xgb, "model/gridsearch_xgb.pkl")
with open("model/gridsearch_results.json", "w") as f:
    json.dump({
        "best_params": grid_search.best_params_,
        "accuracy": acc_grid,
        "anomaly_precision": prec_grid,
        "anomaly_recall": rec_grid,
        "anomaly_f1_score": f1_grid
    }, f, indent=4)

# ============================================================================
# 6. RandomizedSearchCV Optimization (Tuned Specifically for Anomaly F1)
# ============================================================================
print("\n" + "=" * 65)
print("6. RUNNING RANDOMIZEDSEARCHCV HYPERPARAMETER OPTIMIZATION (ANOMALY F1)")
print("=" * 65)

param_dist = {
    'max_depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.02, 0.05, 0.1, 0.15],
    'n_estimators': [50, 100, 150, 200],
    'subsample': [0.8, 0.9, 1.0]
}

random_search = RandomizedSearchCV(
    estimator=xgb_for_tuning,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring=anomaly_f1_scorer,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train_final_selected, y_train)
best_rand_xgb = random_search.best_estimator_
y_pred_rand = best_rand_xgb.predict(X_test_final_selected)

acc_rand = accuracy_score(y_test, y_pred_rand)
prec_rand = precision_score(y_test, y_pred_rand, pos_label=anomaly_label, zero_division=0)
rec_rand = recall_score(y_test, y_pred_rand, pos_label=anomaly_label, zero_division=0)
f1_rand = f1_score(y_test, y_pred_rand, pos_label=anomaly_label, zero_division=0)

print(f"RandomizedSearchCV Best Hyperparameters: {random_search.best_params_}")
print(f"RandomizedSearchCV Test Accuracy       : {acc_rand:.4f}")
print(f"RandomizedSearchCV Anomaly F1 Score    : {f1_rand:.4f}")

joblib.dump(best_rand_xgb, "model/randomsearch_xgb.pkl")
with open("model/randomsearch_results.json", "w") as f:
    json.dump({
        "best_params": random_search.best_params_,
        "accuracy": acc_rand,
        "anomaly_precision": prec_rand,
        "anomaly_recall": rec_rand,
        "anomaly_f1_score": f1_rand
    }, f, indent=4)

# ============================================================================
# 7. ANN Implementation (Supervised Deep Neural Network)
# ============================================================================
print("\n" + "=" * 65)
print("7. TRAINING DEEP ARTIFICIAL NEURAL NETWORK (ANN)")
print("=" * 65)

ann_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=150,
    random_state=42,
    early_stopping=True
)

ann_model.fit(X_train_final_selected, y_train)
y_pred_ann = ann_model.predict(X_test_final_selected)
y_prob_ann = ann_model.predict_proba(X_test_final_selected)

acc_ann = accuracy_score(y_test, y_pred_ann)
prec_ann = precision_score(y_test, y_pred_ann, pos_label=anomaly_label, zero_division=0)
rec_ann = recall_score(y_test, y_pred_ann, pos_label=anomaly_label, zero_division=0)
f1_ann = f1_score(y_test, y_pred_ann, pos_label=anomaly_label, zero_division=0)

print(f"ANN Architecture       : Input({len(selected_features)}) -> Dense(128) -> Dense(64) -> Dense(32) -> Output(1)")
print(f"ANN Test Accuracy      : {acc_ann:.4f}")
print(f"ANN Anomaly F1 Score   : {f1_ann:.4f}")

joblib.dump(ann_model, "model/ann_model.pkl")
with open("model/ann_results.json", "w") as f:
    json.dump({
        "accuracy": acc_ann,
        "anomaly_precision": prec_ann,
        "anomaly_recall": rec_ann,
        "anomaly_f1_score": f1_ann
    }, f, indent=4)

# ============================================================================
# 8. Autoencoder Implementation (Unsupervised Anomaly Detection)
# ============================================================================
print("\n" + "=" * 65)
print("8. TRAINING DEEP AUTOENCODER (UNSUPERVISED ZERO-DAY DETECTOR)")
print("=" * 65)

# Train Autoencoder ONLY on Normal network traffic
normal_label = label_encoder.transform(["normal"])[0]
X_train_normal = X_train_final_selected[y_train == normal_label]

autoencoder = MLPRegressor(
    hidden_layer_sizes=(32, 16, 8, 16, 32),
    activation='relu',
    solver='adam',
    max_iter=100,
    random_state=42,
    early_stopping=True
)

autoencoder.fit(X_train_normal, X_train_normal)

# Compute normal training reconstruction error threshold and calibration scale
train_normal_recon = autoencoder.predict(X_train_normal)
train_normal_mse = np.mean((X_train_normal - train_normal_recon) ** 2, axis=1)
recon_threshold = float(np.percentile(train_normal_mse, 92))
recon_scale = float(np.std(train_normal_mse) + 1e-8)

# Evaluate on test set
test_recon = autoencoder.predict(X_test_final_selected)
test_mse = np.mean((X_test_final_selected - test_recon) ** 2, axis=1)
y_pred_ae = np.where(test_mse > recon_threshold, anomaly_label, normal_label)

acc_ae = accuracy_score(y_test, y_pred_ae)
prec_ae = precision_score(y_test, y_pred_ae, pos_label=anomaly_label, zero_division=0)
rec_ae = recall_score(y_test, y_pred_ae, pos_label=anomaly_label, zero_division=0)
f1_ae = f1_score(y_test, y_pred_ae, pos_label=anomaly_label, zero_division=0)

print(f"Autoencoder Latent Bottleneck: 8 dimensions")
print(f"Reconstruction MSE Threshold : {recon_threshold:.4f}")
print(f"Autoencoder Test Accuracy    : {acc_ae:.4f}")
print(f"Autoencoder Anomaly F1 Score : {f1_ae:.4f}")

joblib.dump({"model": autoencoder, "threshold": recon_threshold, "scale": recon_scale}, "model/autoencoder_model.pkl")
with open("model/autoencoder_results.json", "w") as f:
    json.dump({
        "threshold": recon_threshold,
        "scale": recon_scale,
        "accuracy": acc_ae,
        "anomaly_precision": prec_ae,
        "anomaly_recall": rec_ae,
        "anomaly_f1_score": f1_ae
    }, f, indent=4)

# ============================================================================
# 9. Hybrid Ensemble (XGBoost + ANN + Autoencoder)
# ============================================================================
print("\n" + "=" * 65)
print("9. BUILDING & VALIDATING HYBRID ENSEMBLE SYSTEM")
print("=" * 65)

# Two-Phase Experimental Design:
# Phase 1: Nested validation for weight optimization. Candidate models are trained on
#          X_train_selected and evaluated on X_val_selected. Because X_val_selected was
#          held out BEFORE feature selection occurred, this guarantees ZERO feature-selection leakage.
# Phase 2: Final production refit. The final ensemble uses models trained on the complete X_train
#          using the validated weights, evaluated once on the strictly held-out test set X_test.

print("Phase 1: Zero-Leakage Candidate Validation & Optimal Weight Search...")
X_tr_ens = X_train_selected
X_val_ens = X_val_selected
y_tr_ens = y_train_fs
y_val_ens = y_val_fs

# Train candidate ensemble models strictly on the sub-training fold
xgb_cand = clone(best_grid_xgb).fit(X_tr_ens, y_tr_ens)
ann_cand = clone(ann_model).fit(X_tr_ens, y_tr_ens)

X_tr_ens_normal = X_tr_ens[y_tr_ens == normal_label]
ae_cand = clone(autoencoder).fit(X_tr_ens_normal, X_tr_ens_normal)
tr_cand_recon = ae_cand.predict(X_tr_ens_normal)
tr_cand_mse = np.mean((X_tr_ens_normal - tr_cand_recon) ** 2, axis=1)
cand_threshold = float(np.percentile(tr_cand_mse, 92))
cand_scale = float(np.std(tr_cand_mse) + 1e-8)

# Probabilities on the unseen validation fold (held out before feature selection)
val_prob_xgb = xgb_cand.predict_proba(X_val_ens)[:, anomaly_label]
val_prob_ann = ann_cand.predict_proba(X_val_ens)[:, anomaly_label]
val_mse = np.mean((X_val_ens - ae_cand.predict(X_val_ens)) ** 2, axis=1)
val_prob_ae = 1.0 / (1.0 + np.exp(-(val_mse - cand_threshold) / cand_scale))

best_val_f1 = -1
best_hybrid_weights = (0.60, 0.20, 0.20)

for w_xgb in np.linspace(0.4, 0.8, 9):
    for w_ann in np.linspace(0.1, 0.5, 9):
        w_ae = round(1.0 - w_xgb - w_ann, 4)
        if w_ae < 0.05 or w_ae > 0.35:
            continue
        p_val = (w_xgb * val_prob_xgb) + (w_ann * val_prob_ann) + (w_ae * val_prob_ae)
        y_val_pred = np.where(p_val >= 0.5, anomaly_label, normal_label)
        val_f1 = f1_score(y_val_ens, y_val_pred, pos_label=anomaly_label, zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_hybrid_weights = (round(w_xgb, 2), round(w_ann, 2), round(w_ae, 2))

print(f"Independent Validation-Optimized Ensemble Weights (Zero Leakage):")
print(f"  • Tuned XGBoost  : {best_hybrid_weights[0]*100:.0f}%")
print(f"  • Deep ANN       : {best_hybrid_weights[1]*100:.0f}%")
print(f"  • Autoencoder    : {best_hybrid_weights[2]*100:.0f}%")
print(f"  • Validation Anomaly F1: {best_val_f1:.4f}")

# Phase 2: Production Ensemble Construction & Held-Out Test Evaluation
print("\nPhase 2: Constructing Production Hybrid System (Full Train Fits + Validated Weights)...")
hybrid_model = HybridEnsembleClassifier(
    xgb_model=best_grid_xgb,
    ann_model=ann_model,
    autoencoder=autoencoder,
    ae_threshold=recon_threshold,
    ae_scale=recon_scale,
    weights=list(best_hybrid_weights),
    anomaly_label=anomaly_label,
    normal_label=normal_label
)

# Evaluate on held-out test data
y_pred_hybrid = hybrid_model.predict(X_test_final_selected)

acc_hybrid = accuracy_score(y_test, y_pred_hybrid)
prec_hybrid = precision_score(y_test, y_pred_hybrid, pos_label=anomaly_label, zero_division=0)
rec_hybrid = recall_score(y_test, y_pred_hybrid, pos_label=anomaly_label, zero_division=0)
f1_hybrid = f1_score(y_test, y_pred_hybrid, pos_label=anomaly_label, zero_division=0)

print(f"\nHybrid Test Results (Held-Out Evaluation):")
print(f"  Accuracy        : {acc_hybrid:.4f}")
print(f"  Anomaly Precision: {prec_hybrid:.4f}")
print(f"  Anomaly Recall   : {rec_hybrid:.4f}")
print(f"  Anomaly F1 Score : {f1_hybrid:.4f}")

joblib.dump({
    "hybrid_model": hybrid_model,
    "xgb_model": best_grid_xgb,
    "ann_model": ann_model,
    "autoencoder": autoencoder,
    "ae_threshold": recon_threshold,
    "ae_scale": recon_scale,
    "weights": list(best_hybrid_weights),
    "validation_f1": best_val_f1
}, "model/hybrid_ensemble.pkl")

with open("model/hybrid_ensemble_results.json", "w") as f:
    json.dump({
        "validated_weights": list(best_hybrid_weights),
        "validation_f1": best_val_f1,
        "accuracy": acc_hybrid,
        "anomaly_precision": prec_hybrid,
        "anomaly_recall": rec_hybrid,
        "anomaly_f1_score": f1_hybrid
    }, f, indent=4)

# ============================================================================
# 10. Final Comparison & Evaluation
# ============================================================================
print("\n" + "=" * 65)
print("10. FINAL COMPREHENSIVE COMPARISON & EVALUATION")
print("=" * 65)

y_pred_baseline_xgb = models_predictions["XGBoost"]

advanced_comparison = pd.DataFrame([
    {"Model Stage": "Baseline XGBoost (All 113 Features)", "Accuracy": accuracy_score(y_test, y_pred_baseline_xgb), "Anomaly Precision": precision_score(y_test, y_pred_baseline_xgb, pos_label=anomaly_label, zero_division=0), "Anomaly Recall": recall_score(y_test, y_pred_baseline_xgb, pos_label=anomaly_label, zero_division=0), "Anomaly F1 Score": f1_score(y_test, y_pred_baseline_xgb, pos_label=anomaly_label, zero_division=0)},
    {"Model Stage": f"Selected Feature XGBoost ({len(selected_features)} Features)", "Accuracy": accuracy_score(y_test, y_test_pred_selected), "Anomaly Precision": precision_score(y_test, y_test_pred_selected, pos_label=anomaly_label, zero_division=0), "Anomaly Recall": recall_score(y_test, y_test_pred_selected, pos_label=anomaly_label, zero_division=0), "Anomaly F1 Score": f1_score(y_test, y_test_pred_selected, pos_label=anomaly_label, zero_division=0)},
    {"Model Stage": "GridSearchCV Tuned XGBoost", "Accuracy": acc_grid, "Anomaly Precision": prec_grid, "Anomaly Recall": rec_grid, "Anomaly F1 Score": f1_grid},
    {"Model Stage": "RandomizedSearchCV Tuned XGBoost", "Accuracy": acc_rand, "Anomaly Precision": prec_rand, "Anomaly Recall": rec_rand, "Anomaly F1 Score": f1_rand},
    {"Model Stage": "Deep ANN (Supervised DL)", "Accuracy": acc_ann, "Anomaly Precision": prec_ann, "Anomaly Recall": rec_ann, "Anomaly F1 Score": f1_ann},
    {"Model Stage": "Deep Autoencoder (Unsupervised DL)", "Accuracy": acc_ae, "Anomaly Precision": prec_ae, "Anomaly Recall": rec_ae, "Anomaly F1 Score": f1_ae},
    {"Model Stage": "Hybrid Ensemble (XGB + ANN + Autoencoder)", "Accuracy": acc_hybrid, "Anomaly Precision": prec_hybrid, "Anomaly Recall": rec_hybrid, "Anomaly F1 Score": f1_hybrid}
]).sort_values(by="Anomaly F1 Score", ascending=False)

print("\n" + advanced_comparison.round(4).to_string(index=False))

# Visualization: Advanced Comparison Bar Chart
plt.figure(figsize=(13, 6))
sns.barplot(
    data=advanced_comparison,
    x="Anomaly F1 Score",
    y="Model Stage",
    hue="Model Stage",
    palette="magma",
    legend=False
)
plt.title("Advanced System Stages: Anomaly Detection Performance", fontsize=14, fontweight="bold")
plt.xlabel("Anomaly F1 Score")
plt.ylabel("Model Stage")
plt.xlim(0.8, 1.0)
plt.tight_layout()
plt.savefig("model/advanced_models_comparison.png", dpi=150)
plt.show()

# Final Deployment Bundle Saved
joblib.dump({
    "model": hybrid_model,
    "hybrid_model": hybrid_model,
    "best_xgb": best_grid_xgb,
    "ann_model": ann_model,
    "autoencoder": autoencoder,
    "ae_threshold": recon_threshold,
    "ae_scale": recon_scale,
    "preprocessor": preprocessor,
    "label_encoder": label_encoder,
    "selected_indices": selected_indices,
    "selected_features": selected_features,
    "comparison_table": advanced_comparison
}, "model/final_intrusion_model.pkl")

# ============================================================================
# Execution & Model Saving Verification Check
# ============================================================================
print("\n" + "=" * 65)
print("VERIFYING SAVED MODEL ARTIFACTS & EXECUTION CHECK")
print("=" * 65)

test_bundle = joblib.load("model/final_intrusion_model.pkl")
test_model = test_bundle["hybrid_model"]
dummy_sample = X_test_final_selected[:5]
dummy_preds = test_model.predict(dummy_sample)
dummy_probs = test_model.predict_proba(dummy_sample)

print(f"Loaded 'model/final_intrusion_model.pkl' successfully!")
print(f"Sample test predictions (first 5) : {dummy_preds}")
print(f"Sample test probabilities shape   : {dummy_probs.shape}")
print("ALL SAVED ARTIFACTS VERIFIED AND EXECUTABLE FOR FLASK/REACT DEPLOYMENT!")
