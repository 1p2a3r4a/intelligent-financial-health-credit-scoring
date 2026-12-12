
import pandas as pd
import os

# ==========================================
# INTELLIGENT FINANCIAL HEALTH AND CREDIT
# SCORING SYSTEM
# Dataset Verification
# ==========================================

print("=" * 60)
print("INTELLIGENT FINANCIAL CREDIT SCORING SYSTEM")
print("DATASET VERIFICATION")
print("=" * 60)

# Dataset path
DATASET_PATH = "dataset/cs-training.csv"

# Check whether dataset exists
if not os.path.exists(DATASET_PATH):
    print("\nERROR: Dataset not found!")
    print("Please place cs-training.csv inside the dataset folder.")

else:
    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    # 1. Dataset shape
    print("\n1. DATASET SHAPE")
    print("-" * 40)
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # 2. Column names
    print("\n2. COLUMN NAMES")
    print("-" * 40)
    print(df.columns.tolist())

    # 3. First five records
    print("\n3. FIRST FIVE RECORDS")
    print("-" * 40)
    print(df.head())

    # 4. Dataset information
    print("\n4. DATASET INFORMATION")
    print("-" * 40)
    df.info()

    # 5. Missing values
    print("\n5. MISSING VALUES")
    print("-" * 40)
    print(df.isnull().sum())

    # 6. Missing percentage
    print("\n6. MISSING VALUE PERCENTAGE")
    print("-" * 40)
    missing_percentage = (df.isnull().mean() * 100).round(2)
    print(missing_percentage)

    # 7. Target distribution
    print("\n7. TARGET DISTRIBUTION")
    print("-" * 40)

    target = "SeriousDlqin2yrs"

    if target in df.columns:
        print(df[target].value_counts())
        print("\nTarget Percentage:")
        print((df[target].value_counts(normalize=True) * 100).round(2))

    # 8. Statistical summary
    print("\n8. STATISTICAL SUMMARY")
    print("-" * 40)
    print(df.describe().T)

    # 9. Duplicate records
    print("\n9. DUPLICATE RECORDS")
    print("-" * 40)
    print("Duplicates:", df.duplicated().sum())

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION COMPLETED!")
    print("=" * 60)
