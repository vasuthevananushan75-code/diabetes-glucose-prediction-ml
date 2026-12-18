from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

print("\nLOADING DATASET...")

df = pd.read_csv(DATA)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(
    subset=["target_glucose"]
).copy()

# 1. General statistics
print("\n========== DATASET SUMMARY ==========")

print("Total samples:", len(df))
print("Unique patients:", df["patient_id"].nunique())

print("\nGlucose statistics:")
print(df["target_glucose"].describe().round(2))

# 2. Missing values
feature_cols = [
    c for c in df.columns
    if c not in [
        "patient_id",
        "timestamp",
        "target_glucose"
    ]
]

missing = df[feature_cols].isna().sum()

print("\n========== MISSING VALUES ==========")
print(missing[missing > 0].to_string())

print("Total missing feature values:", missing.sum())

# 3. Duplicate records
duplicates = df.duplicated(
    subset=["patient_id", "timestamp"]
).sum()

print("\nDuplicate patient-timestamp records:", duplicates)

# 4. Extreme values for data review
print("\n========== EXTREME VALUE REVIEW ==========")

print(
    "Values below 40:",
    int((df["target_glucose"] < 40).sum())
)

print(
    "Values above 400:",
    int((df["target_glucose"] > 400).sum())
)

# These are review flags, not automatic deletion rules.

# 5. Patient-wise analysis
patient_summary = df.groupby(
    "patient_id"
).agg(
    sample_count=("target_glucose", "count"),
    mean_glucose=("target_glucose", "mean"),
    median_glucose=("target_glucose", "median"),
    std_glucose=("target_glucose", "std"),
    min_glucose=("target_glucose", "min"),
    max_glucose=("target_glucose", "max")
).round(2).reset_index()

patient_summary.to_csv(
    OUTPUT / "advanced_patient_analysis.csv",
    index=False
)

print("\n========== PATIENT ANALYSIS ==========")
print(
    patient_summary.sort_values(
        "sample_count", ascending=False
    ).head(10).to_string(index=False)
)

# 6. Measurement code analysis
code_cols = [
    c for c in df.columns
    if c.startswith("measurement_code_")
]

if code_cols:
    code_matrix = df[code_cols].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)

    code_names = code_matrix.idxmax(axis=1)

    df["target_code"] = code_names.str.replace(
        "measurement_code_", "", regex=False
    )

    code_summary = df.groupby(
        "target_code"
    ).agg(
        samples=("target_glucose", "count"),
        mean_glucose=("target_glucose", "mean"),
        median_glucose=("target_glucose", "median"),
        std_glucose=("target_glucose", "std")
    ).round(2).reset_index()

    code_summary.to_csv(
        OUTPUT / "glucose_by_measurement_code.csv",
        index=False
    )

    print("\n========== MEASUREMENT CODE ANALYSIS ==========")
    print(code_summary.to_string(index=False))

# 7. Feature correlation
numeric_features = [
    c for c in feature_cols
    if pd.api.types.is_numeric_dtype(df[c])
]

correlations = df[
    numeric_features + ["target_glucose"]
].corr(method="spearman")["target_glucose"]

correlations = correlations.drop(
    "target_glucose"
).dropna()

correlation_report = pd.DataFrame({
    "feature": correlations.index,
    "spearman_correlation": correlations.values
})

correlation_report["absolute_correlation"] = (
    correlation_report["spearman_correlation"].abs()
)

correlation_report = correlation_report.sort_values(
    "absolute_correlation", ascending=False
)

correlation_report.to_csv(
    OUTPUT / "advanced_feature_correlation.csv",
    index=False
)

print("\n========== TOP 15 FEATURE CORRELATIONS ==========")
print(
    correlation_report.head(15).to_string(index=False)
)

# 8. Glucose distribution graph
plt.figure(figsize=(10, 6))

plt.hist(
    df["target_glucose"],
    bins=50
)

plt.xlabel("Glucose (mg/dL)")
plt.ylabel("Frequency")
plt.title("Glucose Value Distribution")

plt.tight_layout()

plt.savefig(
    FIGURES / "advanced_glucose_distribution.png",
    dpi=200
)

plt.close()

# 9. Patient mean glucose graph
patient_plot = patient_summary.sort_values(
    "mean_glucose"
)

plt.figure(figsize=(14, 7))

plt.bar(
    patient_plot["patient_id"],
    patient_plot["mean_glucose"]
)

plt.xticks(rotation=90)
plt.xlabel("Patient ID")
plt.ylabel("Mean Glucose (mg/dL)")
plt.title("Average Glucose by Patient")

plt.tight_layout()

plt.savefig(
    FIGURES / "advanced_patient_glucose.png",
    dpi=200
)

plt.close()

# 10. Measurement code graph
if code_cols:
    plt.figure(figsize=(10, 6))

    plt.bar(
        code_summary["target_code"],
        code_summary["mean_glucose"]
    )

    plt.xlabel("Measurement Code")
    plt.ylabel("Mean Glucose (mg/dL)")
    plt.title("Mean Glucose by Measurement Type")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "glucose_by_measurement_type.png",
        dpi=200
    )

    plt.close()

# 11. Correlation graph
top_features = correlation_report.head(15).sort_values(
    "spearman_correlation"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["feature"],
    top_features["spearman_correlation"]
)

plt.xlabel("Spearman Correlation")
plt.title("Top 15 Feature Correlations")

plt.tight_layout()

plt.savefig(
    FIGURES / "advanced_feature_correlation.png",
    dpi=200
)

plt.close()

print("\nADVANCED DATA ANALYSIS COMPLETED!")
print("----------------------------------")
print("Patient analysis saved.")
print("Measurement code analysis saved.")
print("Feature correlation saved.")
print("Graphs saved in outputs/figures/")
