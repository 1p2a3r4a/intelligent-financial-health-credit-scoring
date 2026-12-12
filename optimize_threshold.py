
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "train_processed.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "xgboost_pipeline.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "evaluation"
)

MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 65)
print("CREDIT SCORING - THRESHOLD OPTIMIZATION")
print("=" * 65)

# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Training dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if "default_binary" not in df.columns:
    raise ValueError("Target column 'default_binary' not found.")

X = df.drop(columns=["default_binary"])
y = df["default_binary"].astype(int)

print("\nDataset shape:", df.shape)
print("Features:", X.shape[1])

print("\nTarget distribution:")
print(y.value_counts())

# ============================================================
# 3. LOAD EXISTING XGBOOST PIPELINE
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"XGBoost model not found: {MODEL_PATH}"
    )

saved_pipeline = joblib.load(MODEL_PATH)

print("\nXGBoost pipeline loaded successfully!")
print("Pipeline type:", type(saved_pipeline))

# ============================================================
# 4. CREATE TRAINING AND VALIDATION SPLIT
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_valid))

# ============================================================
# 5. TRAIN VALIDATION MODEL
# ============================================================

print("\nTraining XGBoost validation model...")

validation_model = clone(saved_pipeline)

validation_model.fit(X_train, y_train)

print("Validation model training completed!")

# ============================================================
# 6. PREDICT DEFAULT PROBABILITIES
# ============================================================

print("\nGenerating validation probabilities...")

probabilities = validation_model.predict_proba(
    X_valid
)[:, 1]

auc = roc_auc_score(y_valid, probabilities)

print("Validation ROC-AUC:", round(auc, 4))

# ============================================================
# 7. TEST DIFFERENT THRESHOLDS
# ============================================================

thresholds = np.arange(0.10, 0.91, 0.05)

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_valid, predictions
    )

    precision = precision_score(
        y_valid,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid,
        predictions,
        zero_division=0
    )

    results.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

results_df = pd.DataFrame(results)

results_path = os.path.join(
    OUTPUT_DIR,
    "threshold_analysis.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\nTHRESHOLD COMPARISON")
print("=" * 65)

print(
    results_df.round(4).to_string(index=False)
)

# ============================================================
# 8. SELECT BEST THRESHOLD USING VALIDATION F1
# ============================================================

best_index = results_df["f1_score"].idxmax()

best_threshold = float(
    results_df.loc[best_index, "threshold"]
)

best_f1 = float(
    results_df.loc[best_index, "f1_score"]
)

print("\nBEST THRESHOLD:", best_threshold)
print("Best validation F1:", round(best_f1, 4))

# ============================================================
# 9. EVALUATE SELECTED THRESHOLD
# ============================================================

final_predictions = (
    probabilities >= best_threshold
).astype(int)

final_accuracy = accuracy_score(
    y_valid, final_predictions
)

final_precision = precision_score(
    y_valid,
    final_predictions,
    zero_division=0
)

final_recall = recall_score(
    y_valid,
    final_predictions,
    zero_division=0
)

final_f1 = f1_score(
    y_valid,
    final_predictions,
    zero_division=0
)

final_cm = confusion_matrix(
    y_valid,
    final_predictions
)

print("\nSELECTED THRESHOLD PERFORMANCE")
print("=" * 65)

print("Accuracy:", round(final_accuracy, 4))
print("Precision:", round(final_precision, 4))
print("Recall:", round(final_recall, 4))
print("F1 Score:", round(final_f1, 4))

print("\nConfusion Matrix:")
print(final_cm)

# ============================================================
# 10. GENERATE THRESHOLD OPTIMIZATION CHART
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["threshold"],
    results_df["precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["threshold"],
    results_df["recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["threshold"],
    results_df["f1_score"],
    marker="o",
    label="F1 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Best threshold = {best_threshold:.2f}"
)

plt.xlabel("Prediction Threshold")
plt.ylabel("Score")
plt.title("XGBoost Threshold Optimization")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "06_threshold_optimization.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nThreshold chart generated!")

# ============================================================
# 11. TRAIN FINAL MODEL ON FULL TRAINING DATA
# ============================================================

print("\nTraining final XGBoost model...")

final_model = clone(saved_pipeline)

final_model.fit(X, y)

print("Final model training completed!")

# ============================================================
# 12. CREATE FINAL MODEL BUNDLE
# ============================================================

bundle = {
    "model": final_model,
    "threshold": best_threshold,
    "feature_names": list(X.columns),
    "model_name": "XGBoost",
    "validation_roc_auc": float(auc),
    "validation_accuracy": float(final_accuracy),
    "validation_precision": float(final_precision),
    "validation_recall": float(final_recall),
    "validation_f1": float(final_f1),
    "threshold_selection_method": "Maximum validation F1 score"
}

bundle_path = os.path.join(
    MODELS_DIR,
    "final_credit_scoring_bundle.pkl"
)

joblib.dump(
    bundle,
    bundle_path
)

print("\nFinal model bundle saved successfully!")

# ============================================================
# 13. SAVE THRESHOLD SUMMARY
# ============================================================

summary = {
    "model_name": "XGBoost",
    "selected_threshold": best_threshold,
    "validation_roc_auc": float(auc),
    "validation_accuracy": float(final_accuracy),
    "validation_precision": float(final_precision),
    "validation_recall": float(final_recall),
    "validation_f1": float(final_f1),
    "confusion_matrix": final_cm.tolist()
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "threshold_optimization_summary.json"
)

import json

with open(summary_path, "w") as file:
    json.dump(summary, file, indent=4)

# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nSelected threshold:", best_threshold)

print("\nGenerated files:")
print("1.", bundle_path)
print("2.", results_path)
print("3.", plot_path)
print("4.", summary_path)

print("\nNext task: Flask Web Application Development")
