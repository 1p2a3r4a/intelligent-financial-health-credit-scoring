
import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ============================================================
# 1. SETTINGS
# ============================================================

TRAIN_PATH = "dataset/train_processed.csv"
TEST_PATH = "dataset/test_processed.csv"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs/evaluation"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("INTELLIGENT FINANCIAL HEALTH AND CREDIT SCORING SYSTEM")
print("MODEL TRAINING AND EVALUATION")
print("=" * 70)

# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

print("\nSTEP 1: Loading processed datasets...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "default_binary"

if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError("Target column default_binary is missing!")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET].astype(int)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].astype(int)

# Ensure identical feature columns and order
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match!")

# Convert features to numeric
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

# Check for missing and infinite values
if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing values found in features. Check preprocessing.")

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Infinite values found in training features.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Infinite values found in testing features.")

feature_names = X_train.columns.tolist()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Number of features:", len(feature_names))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# ============================================================
# 3. DEFINE STRATIFIED CROSS VALIDATION
# ============================================================

print("\nSTEP 2: Preparing 5-Fold Stratified Cross Validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# ============================================================
# 4. DEFINE MACHINE LEARNING PIPELINES
# ============================================================

# IMPORTANT:
# Scaling and SMOTE are inside the pipeline.
# Therefore, SMOTE is applied only to each training fold.
# The validation fold and final test set remain untouched.

xgb_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),

        ("smote", SMOTE(
            random_state=RANDOM_STATE,
            k_neighbors=5
        )),

        ("classifier", XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0
        ))
    ]
)

logistic_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),

        ("smote", SMOTE(
            random_state=RANDOM_STATE,
            k_neighbors=5
        )),

        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=RANDOM_STATE
        ))
    ]
)

models = {
    "XGBoost": xgb_pipeline,
    "Logistic Regression": logistic_pipeline
}

# ============================================================
# 5. CROSS VALIDATION
# ============================================================

print("\nSTEP 3: Starting 5-Fold Cross Validation...")
print("This may take some time. Please wait.")

cv_summary = []

for model_name, pipeline in models.items():

    print("\n" + "-" * 60)
    print("Cross Validation:", model_name)
    print("-" * 60)

    cv_results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    result = {"Model": model_name}

    for metric in scoring.keys():

        scores = cv_results[f"test_{metric}"]

        mean_score = scores.mean()
        std_score = scores.std()

        result[f"{metric}_mean"] = mean_score
        result[f"{metric}_std"] = std_score

        print(
            f"{metric.upper():12s}: "
            f"{mean_score:.4f} +/- {std_score:.4f}"
        )

    cv_summary.append(result)

# Save cross-validation results
cv_df = pd.DataFrame(cv_summary)

cv_df.to_csv(
    f"{OUTPUT_DIR}/cross_validation_results.csv",
    index=False
)

# ============================================================
# 6. TRAIN FINAL MODELS
# ============================================================

print("\nSTEP 4: Training final models on complete training data...")

trained_models = {}

for model_name, pipeline in models.items():

    print("\nTraining:", model_name)

    pipeline.fit(X_train, y_train)

    trained_models[model_name] = pipeline

    filename = (
        "xgboost_pipeline.pkl"
        if model_name == "XGBoost"
        else "logistic_regression_pipeline.pkl"
    )

    joblib.dump(
        pipeline,
        f"{MODEL_DIR}/{filename}"
    )

    print("Saved:", f"{MODEL_DIR}/{filename}")

# ============================================================
# 7. TEST SET EVALUATION
# ============================================================

print("\nSTEP 5: Evaluating models on untouched test data...")

evaluation_results = []
predictions = {}

for model_name, pipeline in trained_models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    predictions[model_name] = {
        "predicted": y_pred,
        "probability": y_probability
    }

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_probability)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Non-Default", "Default"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    evaluation_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    })

# Save evaluation metrics
evaluation_df = pd.DataFrame(evaluation_results)

evaluation_df.to_csv(
    f"{OUTPUT_DIR}/model_evaluation_results.csv",
    index=False
)

# ============================================================
# 8. CONFUSION MATRIX CHARTS
# ============================================================

print("\nSTEP 6: Generating confusion matrix charts...")

for model_name, pipeline in trained_models.items():

    y_pred = predictions[model_name]["predicted"]

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Default", "Default"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    filename = (
        "01_xgboost_confusion_matrix.png"
        if model_name == "XGBoost"
        else "02_logistic_confusion_matrix.png"
    )

    plt.savefig(
        f"{OUTPUT_DIR}/{filename}",
        dpi=300
    )

    plt.close()

# ============================================================
# 9. ROC CURVE COMPARISON
# ============================================================

print("Generating ROC curve...")

plt.figure(figsize=(9, 7))

for model_name in trained_models.keys():

    probability = predictions[model_name]["probability"]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probability
    )

    auc_value = roc_auc_score(y_test, probability)

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/03_roc_curve_comparison.png",
    dpi=300
)

plt.close()

# ============================================================
# 10. FEATURE IMPORTANCE - XGBOOST
# ============================================================

print("Generating XGBoost feature importance...")

xgb_model = trained_models["XGBoost"].named_steps["classifier"]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    f"{OUTPUT_DIR}/xgboost_feature_importance.csv",
    index=False
)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 XGBoost Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/04_xgboost_feature_importance.png",
    dpi=300
)

plt.close()

# ============================================================
# 11. LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

print("Generating Logistic Regression coefficients...")

lr_model = trained_models[
    "Logistic Regression"
].named_steps["classifier"]

coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": lr_model.coef_[0]
})

coefficient_df["Absolute_Coefficient"] = (
    coefficient_df["Coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

coefficient_df.to_csv(
    f"{OUTPUT_DIR}/logistic_regression_coefficients.csv",
    index=False
)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=coefficient_df.head(15),
    x="Coefficient",
    y="Feature"
)

plt.title("Top Logistic Regression Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/05_logistic_regression_coefficients.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. SAVE MODEL COMPARISON SUMMARY
# ============================================================

print("\nSTEP 7: Saving final comparison...")

best_model = evaluation_df.sort_values(
    by="ROC_AUC",
    ascending=False
).iloc[0]

summary = {
    "best_model_by_roc_auc": best_model["Model"],
    "test_metrics": evaluation_results,
    "cross_validation": cv_summary,
    "feature_names": feature_names
}

with open(
    f"{OUTPUT_DIR}/training_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("MODEL TRAINING AND EVALUATION COMPLETED")
print("=" * 70)

print("\nMODEL COMPARISON:")
print(evaluation_df.to_string(index=False))

print("\nBEST MODEL BASED ON TEST ROC-AUC:")
print(best_model["Model"])

print("\nSaved model files:")

for file in os.listdir(MODEL_DIR):
    if file.endswith(".pkl"):
        print(" -", file)

print("\nEvaluation files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", file)

print("\nAll models and evaluation results have been saved.")
print("=" * 70)
