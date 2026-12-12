
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# =====================================================
# INTELLIGENT FINANCIAL HEALTH AND CREDIT SCORING
# DATA CLEANING + FEATURE ENGINEERING
# =====================================================

print("=" * 65)
print("FINANCIAL CREDIT SCORING - DATA PREPROCESSING")
print("=" * 65)

# Create output directories
os.makedirs("outputs/eda", exist_ok=True)
os.makedirs("outputs/evaluation", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -----------------------------------------------------
# STEP 1: LOAD DATASET
# -----------------------------------------------------

df = pd.read_csv("dataset/cs-training.csv")

print("\nOriginal dataset:", df.shape)

# Remove unnecessary index
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Rename target
df = df.rename(
    columns={"SeriousDlqin2yrs": "default_binary"}
)

print("After removing index:", df.shape)

# -----------------------------------------------------
# STEP 2: SEPARATE FEATURES AND TARGET
# -----------------------------------------------------

X = df.drop(columns=["default_binary"]).copy()
y = df["default_binary"].copy()

# Age 0 is not a valid borrower age.
# Treat it as missing rather than retaining an invalid value.
X.loc[X["age"] <= 0, "age"] = np.nan

# -----------------------------------------------------
# STEP 3: TRAIN-TEST SPLIT
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# -----------------------------------------------------
# STEP 4: MISSING VALUE IMPUTATION
# -----------------------------------------------------

print("\nMISSING VALUE TREATMENT")

imputer = SimpleImputer(strategy="median")

X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_test_imputed = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("\nTraining missing values after imputation:")
print(X_train_imputed.isnull().sum().sum())

print("Testing missing values after imputation:")
print(X_test_imputed.isnull().sum().sum())

# -----------------------------------------------------
# STEP 5: IQR-BASED OUTLIER TREATMENT
# -----------------------------------------------------

# Apply IQR capping to highly skewed continuous
# financial variables.
#
# Retain genuine delinquency counts and borrower
# characteristics because they contain risk information.

outlier_columns = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "MonthlyIncome"
]

iqr_limits = {}
outlier_summary = []

print("\nIQR OUTLIER CAPPING")

for column in outlier_columns:

    Q1 = X_train_imputed[column].quantile(0.25)
    Q3 = X_train_imputed[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    iqr_limits[column] = {
        "lower": lower_limit,
        "upper": upper_limit
    }

    train_count = (
        (X_train_imputed[column] < lower_limit) |
        (X_train_imputed[column] > upper_limit)
    ).sum()

    test_count = (
        (X_test_imputed[column] < lower_limit) |
        (X_test_imputed[column] > upper_limit)
    ).sum()

    X_train_imputed[column] = X_train_imputed[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

    X_test_imputed[column] = X_test_imputed[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

    outlier_summary.append({
        "Feature": column,
        "Lower_Limit": lower_limit,
        "Upper_Limit": upper_limit,
        "Training_Values_Capped": int(train_count),
        "Testing_Values_Capped": int(test_count)
    })

    print(f"\n{column}")
    print("Lower limit:", round(lower_limit, 2))
    print("Upper limit:", round(upper_limit, 2))
    print("Training values capped:", train_count)
    print("Testing values capped:", test_count)

# Save outlier treatment report
pd.DataFrame(outlier_summary).to_csv(
    "outputs/eda/outlier_treatment_summary.csv",
    index=False
)

# -----------------------------------------------------
# STEP 6: FEATURE ENGINEERING
# -----------------------------------------------------

def create_features(data):

    data = data.copy()

    # 1. Income-to-debt ratio
    data["income_to_debt_ratio"] = (
        data["MonthlyIncome"] /
        (data["DebtRatio"] + 0.01)
    )

    # 2. Utilization per credit line
    data["utilization_per_line"] = (
        data["RevolvingUtilizationOfUnsecuredLines"] /
        (data["NumberOfOpenCreditLinesAndLoans"] + 0.01)
    )

    # 3. Total late payments
    data["total_late_payments"] = (
        data["NumberOfTime30-59DaysPastDueNotWorse"] +
        data["NumberOfTime60-89DaysPastDueNotWorse"] +
        data["NumberOfTimes90DaysLate"]
    )

    # 4. Age squared
    data["age_squared"] = data["age"] ** 2

    # 5. Income per age
    data["income_per_age"] = (
        data["MonthlyIncome"] /
        (data["age"] + 0.01)
    )

    return data

X_train_final = create_features(X_train_imputed)
X_test_final = create_features(X_test_imputed)

# -----------------------------------------------------
# STEP 7: CHECK FINAL DATA
# -----------------------------------------------------

print("\n" + "=" * 65)
print("FEATURE ENGINEERING RESULTS")
print("=" * 65)

print("\nOriginal feature count:", X_train.shape[1])
print("Final feature count:", X_train_final.shape[1])

print("\nFinal feature names:")
for feature in X_train_final.columns:
    print("-", feature)

print("\nTraining missing values:",
      X_train_final.isnull().sum().sum())

print("Testing missing values:",
      X_test_final.isnull().sum().sum())

print("\nInfinite values in training:",
      np.isinf(X_train_final.to_numpy()).sum())

print("Infinite values in testing:",
      np.isinf(X_test_final.to_numpy()).sum())

# -----------------------------------------------------
# STEP 8: SAVE PROCESSED DATASETS
# -----------------------------------------------------

train_processed = X_train_final.copy()
train_processed["default_binary"] = y_train

test_processed = X_test_final.copy()
test_processed["default_binary"] = y_test

train_processed.to_csv(
    "dataset/train_processed.csv",
    index=False
)

test_processed.to_csv(
    "dataset/test_processed.csv",
    index=False
)

# Save fitted preprocessing objects
preprocessing_bundle = {
    "imputer": imputer,
    "iqr_limits": iqr_limits,
    "feature_names": list(X_train_final.columns),
    "outlier_columns": outlier_columns
}

joblib.dump(
    preprocessing_bundle,
    "models/preprocessing_bundle.pkl"
)

# -----------------------------------------------------
# STEP 9: FINAL SUMMARY
# -----------------------------------------------------

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nTraining dataset:", train_processed.shape)
print("Testing dataset:", test_processed.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nSaved files:")
print("1. dataset/train_processed.csv")
print("2. dataset/test_processed.csv")
print("3. models/preprocessing_bundle.pkl")
print("4. outputs/eda/outlier_treatment_summary.csv")

print("\nDAY 1 - DATA PREPROCESSING COMPLETED!")
