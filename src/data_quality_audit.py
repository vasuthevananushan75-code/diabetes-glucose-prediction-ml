import pandas as pd

df = pd.read_csv(
    "data/processed/diabetes_all_records.csv",
    dtype="string",
    keep_default_na=False
)

df["code_num"] = pd.to_numeric(
    df["code"], errors="coerce"
)

df["value_num"] = pd.to_numeric(
    df["value"], errors="coerce"
)

glucose_codes = [48, 57, 58, 59, 60, 61, 62, 63, 64]

g = df[
    df["code_num"].isin(glucose_codes)
].copy()

print("\n========== GLUCOSE RECORD AUDIT ==========")

print("Total glucose records:", len(g))

print("\n========== CODE-WISE VALUE DISTRIBUTION ==========")

summary = g.groupby("code_num").agg(
    records=("value_num", "count"),
    zero=("value_num", lambda x: (x == 0).sum()),
    below_40=("value_num", lambda x: ((x > 0) & (x < 40)).sum()),
    normal_range=("value_num", lambda x: ((x >= 40) & (x <= 400)).sum()),
    above_400=("value_num", lambda x: (x > 400).sum()),
    minimum=("value_num", "min"),
    maximum=("value_num", "max")
)

print(summary.to_string())

columns = [
    "patient_id", "date", "time", "code", "value"
]

print("\n========== ZERO GLUCOSE RECORDS ==========")

zero = g[g["value_num"] == 0]
print("Count:", len(zero))
print(zero[columns].head(30).to_string(index=False))

print("\n========== LOW GLUCOSE RECORDS (1-39) ==========")

low = g[
    (g["value_num"] > 0) &
    (g["value_num"] < 40)
]

print("Count:", len(low))
print(low[columns].head(30).to_string(index=False))

print("\n========== HIGH GLUCOSE RECORDS (>400) ==========")

high = g[g["value_num"] > 400]

print("Count:", len(high))
print(high[columns].head(30).to_string(index=False))

print("\n========== DUPLICATE TIMESTAMPS ==========")

duplicates = g[
    g.duplicated(
        subset=["patient_id", "date", "time"],
        keep=False
    )
].sort_values(
    ["patient_id", "date", "time"]
)

print("Duplicate timestamp rows:", len(duplicates))
print(duplicates[columns].head(30).to_string(index=False))

print("\n========== AUDIT COMPLETED ==========")
