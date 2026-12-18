from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "diabetes_all_records.csv"
OUTPUT = ROOT / "data" / "processed"
REVIEW = ROOT / "outputs" / "data_quality_review"

REVIEW.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    INPUT,
    dtype="string",
    keep_default_na=False
)

df["code_num"] = pd.to_numeric(
    df["code"], errors="coerce"
)

df["value_num"] = pd.to_numeric(
    df["value"], errors="coerce"
)

glucose_codes = [
    48, 57, 58, 59, 60, 61, 62, 63, 64
]

# Identify invalid glucose measurements only
invalid_mask = (
    df["code_num"].isin(glucose_codes)
    & (
        df["value_num"].isna()
        | (df["value_num"] <= 0)
    )
)

removed = df[invalid_mask].copy()
cleaned = df[~invalid_mask].copy()

# Preserve original columns
original_columns = [
    c for c in df.columns
    if c not in ["code_num", "value_num"]
]

cleaned[original_columns].to_csv(
    OUTPUT / "diabetes_cleaned.csv",
    index=False
)

removed[original_columns].to_csv(
    REVIEW / "removed_invalid_glucose_records.csv",
    index=False
)

# Quality summary
valid_glucose = cleaned[
    cleaned["code_num"].isin(glucose_codes)
]

summary = {
    "original_records": int(len(df)),
    "removed_invalid_glucose_records": int(len(removed)),
    "cleaned_records": int(len(cleaned)),
    "valid_glucose_records": int(len(valid_glucose)),
    "patients": int(cleaned["patient_id"].nunique()),
    "low_readings_below_40": int(
        ((valid_glucose["value_num"] > 0) &
         (valid_glucose["value_num"] < 40)).sum()
    ),
    "high_readings_above_400": int(
        (valid_glucose["value_num"] > 400).sum()
    ),
    "minimum_glucose": float(
        valid_glucose["value_num"].min()
    ),
    "maximum_glucose": float(
        valid_glucose["value_num"].max()
    )
}

with open(
    REVIEW / "cleaning_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\n========== DATA CLEANING COMPLETED ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nClean dataset:")
print(OUTPUT / "diabetes_cleaned.csv")

print("\nRemoved records:")
print(REVIEW / "removed_invalid_glucose_records.csv")

print("\nOriginal dataset preserved.")
