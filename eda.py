
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_PATH = "dataset/train_processed.csv"
OUTPUT_DIR = "outputs/eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")

print("=" * 65)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded:", df.shape)

if "default_binary" not in df.columns:
    raise ValueError("Target column default_binary is missing!")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["default_binary"])

df["default_binary"] = df["default_binary"].astype(int)

# ============================================================
# 3. CREATE VISUALIZATION SAMPLE
# ============================================================

plot_df = pd.concat(
    [
        group.sample(
            n=min(len(group), 15000),
            random_state=42
        )
        for _, group in df.groupby("default_binary")
    ],
    ignore_index=True
)

print("EDA sample:", plot_df.shape)
print("Target column available:", "default_binary" in plot_df.columns)

print("\nTarget distribution:")
print(plot_df["default_binary"].value_counts())

# ============================================================
# 4. HELPER FUNCTION FOR HISTOGRAMS
# ============================================================

def save_histogram(data, feature, title, xlabel, filename, bins=40,
                   log_scale=False):

    plt.figure(figsize=(10, 6))

    # Use only valid numeric values
    temp = data[[feature, "default_binary"]].copy()
    temp[feature] = pd.to_numeric(temp[feature], errors="coerce")
    temp = temp.replace([np.inf, -np.inf], np.nan)
    temp = temp.dropna(subset=[feature, "default_binary"])

    # Log scale requires positive values
    if log_scale:
        temp = temp[temp[feature] > 0]

    sns.histplot(
        data=temp,
        x=feature,
        hue="default_binary",
        bins=bins,
        kde=False,
        element="step",
        stat="density",
        common_norm=False,
        log_scale=log_scale
    )

    plt.title(title, fontsize=15)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{filename}",
        dpi=300
    )

    plt.close()

# ============================================================
# 5. CHART 1 - TARGET DISTRIBUTION PIE
# ============================================================

print("\nGenerating Chart 1...")

target_counts = df["default_binary"].value_counts().sort_index()

plt.figure(figsize=(8, 6))

plt.pie(
    target_counts.values,
    labels=["Non-Default", "Default"],
    autopct="%1.2f%%",
    startangle=90,
    explode=(0, 0.08),
    shadow=True
)

plt.title("Credit Default Distribution", fontsize=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_target_distribution_pie.png", dpi=300)
plt.close()

# ============================================================
# 6. CHART 2 - TARGET BAR
# ============================================================

print("Generating Chart 2...")

plt.figure(figsize=(8, 6))

sns.countplot(data=df, x="default_binary")

plt.title("Default vs Non-Default Customers", fontsize=15)
plt.xlabel("Default Status")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["Non-Default", "Default"])

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_target_distribution_bar.png", dpi=300)
plt.close()

# ============================================================
# 7. CHART 3 - AGE DISTRIBUTION
# ============================================================

print("Generating Chart 3...")

save_histogram(
    plot_df,
    "age",
    "Age Distribution by Default Status",
    "Age",
    "03_age_distribution.png"
)

# ============================================================
# 8. CHART 4 - MONTHLY INCOME
# ============================================================

print("Generating Chart 4...")

save_histogram(
    plot_df,
    "MonthlyIncome",
    "Monthly Income Distribution by Default Status",
    "Monthly Income (log scale)",
    "04_monthly_income_distribution.png",
    log_scale=True
)

# ============================================================
# 9. CHART 5 - CREDIT UTILIZATION
# ============================================================

print("Generating Chart 5...")

save_histogram(
    plot_df,
    "RevolvingUtilizationOfUnsecuredLines",
    "Credit Utilization by Default Status",
    "Revolving Credit Utilization",
    "05_credit_utilization.png"
)

# ============================================================
# 10. CHART 6 - DEBT RATIO
# ============================================================

print("Generating Chart 6...")

save_histogram(
    plot_df,
    "DebtRatio",
    "Debt Ratio Distribution by Default Status",
    "Debt Ratio",
    "06_debt_ratio_distribution.png"
)

# ============================================================
# 11. CHART 7 - CORRELATION HEATMAP
# ============================================================

print("Generating Chart 7...")

numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    annot_kws={"size": 7}
)

plt.title("Feature Correlation Heatmap", fontsize=17)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/07_correlation_heatmap.png", dpi=300)
plt.close()

# ============================================================
# 12. CHART 8 - FEATURE CORRELATION
# ============================================================

print("Generating Chart 8...")

target_corr = (
    correlation_matrix["default_binary"]
    .drop("default_binary")
    .sort_values(key=abs, ascending=False)
)

target_corr.to_csv(
    f"{OUTPUT_DIR}/feature_target_correlations.csv",
    header=["Correlation"]
)

plt.figure(figsize=(11, 7))

sns.barplot(
    x=target_corr.values,
    y=target_corr.index
)

plt.title("Feature Correlation with Credit Default", fontsize=15)
plt.xlabel("Correlation with Default")
plt.ylabel("Features")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/08_feature_correlation.png", dpi=300)
plt.close()

# ============================================================
# 13. CHART 9 - FINANCIAL BOXPLOTS
# ============================================================

print("Generating Chart 9...")

box_features = [
    "age",
    "MonthlyIncome",
    "DebtRatio",
    "RevolvingUtilizationOfUnsecuredLines"
]

box_data = df[
    box_features + ["default_binary"]
].melt(
    id_vars="default_binary",
    var_name="Feature",
    value_name="Value"
)

box_data = box_data.replace([np.inf, -np.inf], np.nan)
box_data = box_data.dropna(subset=["Value"])

g = sns.catplot(
    data=box_data,
    x="default_binary",
    y="Value",
    col="Feature",
    kind="box",
    col_wrap=2,
    sharey=False,
    height=4,
    aspect=1.3
)

g.set_axis_labels("Default Status", "Value")
g.set_titles("{col_name}")

g.figure.suptitle(
    "Financial Feature Distribution by Default Status",
    fontsize=16,
    y=1.03
)

g.savefig(
    f"{OUTPUT_DIR}/09_financial_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

# ============================================================
# 14. CHART 10 - LATE PAYMENT ANALYSIS
# ============================================================

print("Generating Chart 10...")

late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

available_columns = [
    col for col in late_payment_columns if col in df.columns
]

late_payment_means = (
    df.groupby("default_binary")[available_columns]
    .mean()
    .T
)

late_payment_means.columns = ["Non-Default", "Default"]

late_payment_means.to_csv(
    f"{OUTPUT_DIR}/late_payment_summary.csv"
)

late_payment_means.plot(
    kind="bar",
    figsize=(11, 7)
)

plt.title("Average Late Payments by Default Status", fontsize=15)
plt.xlabel("Late Payment Categories")
plt.ylabel("Average Number of Late Payments")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Customer Type")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/10_late_payment_analysis.png", dpi=300)
plt.close()

# ============================================================
# 15. DESCRIPTIVE STATISTICS
# ============================================================

print("\nGenerating descriptive statistics...")

df.describe().T.to_csv(
    f"{OUTPUT_DIR}/descriptive_statistics.csv"
)

# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nDataset shape:", df.shape)
print("EDA sample shape:", plot_df.shape)

print("\nGenerated files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", file)

print("\nAll files saved in:", OUTPUT_DIR)

print("=" * 65)
