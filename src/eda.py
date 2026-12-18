from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "diabetes_all_records.csv"
OUTPUT = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"

if not INPUT.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT}")

df = pd.read_csv(INPUT, dtype="string", keep_default_na=False)

# Documented dataset codes
CODE_MAP = {
    33: "Regular insulin",
    34: "NPH insulin",
    35: "UltraLente insulin",
    48: "Unspecified blood glucose",
    57: "Unspecified blood glucose",
    58: "Pre-breakfast glucose",
    59: "Post-breakfast glucose",
    60: "Pre-lunch glucose",
    61: "Post-lunch glucose",
    62: "Pre-supper glucose",
    63: "Post-supper glucose",
    64: "Pre-snack glucose",
    65: "Hypoglycemic symptoms",
    66: "Typical meal",
    67: "More-than-usual meal",
    68: "Less-than-usual meal",
    69: "Typical exercise",
    70: "More-than-usual exercise",
    71: "Less-than-usual exercise",
    72: "Special event"
}

GLUCOSE_CODES = [48, 57, 58, 59, 60, 61, 62, 63, 64]

# Convert data types
df["code_num"] = pd.to_numeric(df["code"], errors="coerce")
df["value_numeric"] = pd.to_numeric(df["value"], errors="coerce")

df["parsed_date"] = pd.to_datetime(
    df["date"], format="%m-%d-%Y", errors="coerce"
)

df["parsed_time"] = pd.to_datetime(
    df["time"], format="%H:%M", errors="coerce"
)

df["timestamp"] = pd.to_datetime(
    df["date"] + " " + df["time"],
    format="%m-%d-%Y %H:%M",
    errors="coerce"
)

def get_description(code):
    if pd.isna(code):
        return "Invalid or missing code"
    return CODE_MAP.get(int(code), f"Undocumented code ({int(code)})")

def get_category(code):
    if pd.isna(code):
        return "Unclassified"

    code = int(code)

    if code in GLUCOSE_CODES:
        return "Blood glucose"
    if code in [33, 34, 35]:
        return "Insulin"
    if code == 65:
        return "Hypoglycemic symptoms"
    if code in [66, 67, 68]:
        return "Meal"
    if code in [69, 70, 71]:
        return "Exercise"
    if code == 72:
        return "Special event"

    return "Undocumented / other"

df["code_description"] = df["code_num"].apply(get_description)
df["record_category"] = df["code_num"].apply(get_category)

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# Save audited dataset without deleting original records
df.to_csv(OUTPUT / "diabetes_audited.csv", index=False)

# Code summary
code_summary = (
    df.groupby(["code", "code_description", "record_category"])
    .size()
    .reset_index(name="record_count")
    .sort_values("record_count", ascending=False)
)

code_summary.to_csv(OUTPUT / "code_summary.csv", index=False)

# Extract documented glucose records
glucose = df[
    df["code_num"].isin(GLUCOSE_CODES)
    & df["value_numeric"].notna()
].copy()

# Patient-wise glucose summary
patient_summary = (
    glucose.groupby("patient_id")["value_numeric"]
    .agg(
        record_count="count",
        mean_glucose="mean",
        median_glucose="median",
        min_glucose="min",
        max_glucose="max"
    )
    .round(2)
    .reset_index()
    .sort_values("mean_glucose")
)

patient_summary.to_csv(
    OUTPUT / "patient_glucose_summary.csv",
    index=False
)

# GRAPH 1: Record distribution by code
code_counts = df["code_num"].value_counts().sort_index()

plt.figure(figsize=(12, 6))
plt.bar(code_counts.index.astype(str), code_counts.values)
plt.title("Record Count by Data Code")
plt.xlabel("Data Code")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(FIGURES / "code_distribution.png", dpi=200)
plt.close()

# GRAPH 2: Glucose distribution
if not glucose.empty:
    plt.figure(figsize=(10, 6))
    plt.hist(glucose["value_numeric"], bins=30)
    plt.title("Blood Glucose Distribution")
    plt.xlabel("Recorded Glucose Value (mg/dL)")
    plt.ylabel("Number of Measurements")
    plt.tight_layout()
    plt.savefig(FIGURES / "glucose_distribution.png", dpi=200)
    plt.close()

# GRAPH 3: Average glucose by patient
if not patient_summary.empty:
    plot_data = patient_summary.sort_values("mean_glucose")

    plt.figure(figsize=(12, 14))
    plt.barh(
        plot_data["patient_id"],
        plot_data["mean_glucose"]
    )
    plt.title("Average Recorded Glucose by Patient")
    plt.xlabel("Mean Glucose Value (mg/dL)")
    plt.ylabel("Patient")
    plt.tight_layout()
    plt.savefig(
        FIGURES / "average_glucose_by_patient.png",
        dpi=200
    )
    plt.close()

# GRAPH 4: Patient 01 glucose trend
patient_01 = glucose[
    (glucose["patient_id"] == "data-01")
    & glucose["timestamp"].notna()
].sort_values("timestamp")

if not patient_01.empty:
    plt.figure(figsize=(12, 5))
    plt.plot(
        patient_01["timestamp"],
        patient_01["value_numeric"],
        marker="."
    )
    plt.title("Blood Glucose Trend - Patient 01")
    plt.xlabel("Date")
    plt.ylabel("Glucose Value (mg/dL)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(
        FIGURES / "patient_01_glucose_trend.png",
        dpi=200
    )
    plt.close()

# Data quality report
invalid_dates = int(df["parsed_date"].isna().sum())
invalid_times = int(df["parsed_time"].isna().sum())
invalid_values = int(df["value_numeric"].isna().sum())

undocumented_codes = sorted(
    int(x) for x in df.loc[
        df["code_num"].notna()
        & ~df["code_num"].isin(list(CODE_MAP.keys())),
        "code_num"
    ].unique()
)

report = [
    "DIABETES DATASET - DATA QUALITY REPORT",
    "--------------------------------------",
    f"Total records: {len(df)}",
    f"Unique patients: {df['patient_id'].nunique()}",
    f"Invalid dates: {invalid_dates}",
    f"Invalid times: {invalid_times}",
    f"Missing/non-numeric values: {invalid_values}",
    f"Documented glucose records: {len(glucose)}",
    f"Undocumented codes: {undocumented_codes}",
    "",
    "Original records are preserved.",
    "Undocumented codes are not assumed to be glucose records."
]

(OUTPUT / "data_quality_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("----------------------------")
print("Total Records:", len(df))
print("Patients:", df["patient_id"].nunique())
print("Documented Glucose Records:", len(glucose))
print("Invalid Dates:", invalid_dates)
print("Invalid Times:", invalid_times)
print("Invalid Values:", invalid_values)
print("Undocumented Codes:", undocumented_codes)

print("\nGraphs saved in:")
print(FIGURES)

print("\nData files saved in:")
print(OUTPUT)
