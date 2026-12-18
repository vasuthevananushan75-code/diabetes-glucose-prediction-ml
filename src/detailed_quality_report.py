from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "diabetes_all_records.csv"
OUTPUT = ROOT / "outputs" / "data_quality_review"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, dtype="string", keep_default_na=False)

df["code_num"] = pd.to_numeric(df["code"], errors="coerce")
df["value_num"] = pd.to_numeric(df["value"], errors="coerce")

glucose_codes = [48, 57, 58, 59, 60, 61, 62, 63, 64]

g = df[
    df["code_num"].isin(glucose_codes)
].copy()

# 1. Code-wise quality summary
summary = g.groupby("code_num").agg(
    total_records=("value_num", "count"),
    zero_values=("value_num", lambda x: (x == 0).sum()),
    low_values=("value_num", lambda x: ((x > 0) & (x < 40)).sum()),
    normal_values=("value_num", lambda x: ((x >= 40) & (x <= 400)).sum()),
    high_values=("value_num", lambda x: (x > 400).sum()),
    minimum=("value_num", "min"),
    maximum=("value_num", "max")
).reset_index()

summary.to_csv(
    OUTPUT / "glucose_code_quality_summary.csv",
    index=False
)

# 2. Zero values
zero = g[g["value_num"] == 0].copy()

zero.to_csv(
    OUTPUT / "zero_glucose_records.csv",
    index=False
)

# 3. Positive low readings
low = g[
    (g["value_num"] > 0) &
    (g["value_num"] < 40)
].copy()

low.to_csv(
    OUTPUT / "low_glucose_records.csv",
    index=False
)

# 4. High readings
high = g[g["value_num"] > 400].copy()

high.to_csv(
    OUTPUT / "high_glucose_records.csv",
    index=False
)

# 5. Same timestamp glucose records
duplicate_mask = g.duplicated(
    subset=["patient_id", "date", "time"],
    keep=False
)

same_timestamp = g[duplicate_mask].copy()

same_timestamp.to_csv(
    OUTPUT / "same_timestamp_glucose_records.csv",
    index=False
)

# 6. Exact duplicate rows
exact_duplicates = g[
    g.duplicated(
        subset=["patient_id", "date", "time", "code", "value"],
        keep=False
    )
].copy()

exact_duplicates.to_csv(
    OUTPUT / "exact_duplicate_records.csv",
    index=False
)

print("\n========== DATA QUALITY REPORT ==========")

print("Total glucose records:", len(g))
print("Zero readings:", len(zero))
print("Positive readings below 40:", len(low))
print("Readings above 400:", len(high))
print("Same timestamp records:", len(same_timestamp))
print("Exact duplicate records:", len(exact_duplicates))

print("\n========== CODE-WISE SUMMARY ==========")
print(summary.to_string(index=False))

print("\n========== ZERO RECORDS ==========")
print(zero[
    ["patient_id", "date", "time", "code", "value"]
].to_string(index=False))

print("\n========== FILES SAVED ==========")
for file in OUTPUT.iterdir():
    print(file.name)

print("\nDATA QUALITY REVIEW COMPLETED!")
