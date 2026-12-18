from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "diabetes_cleaned.csv"
OUTPUT = ROOT / "data" / "processed"
REPORT = ROOT / "outputs" / "data_quality_review"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

print("\nLOADING CLEANED DATASET...")

df = pd.read_csv(INPUT, dtype=str, keep_default_na=False)

df["code_num"] = pd.to_numeric(df["code"], errors="coerce")
df["value_num"] = pd.to_numeric(df["value"], errors="coerce")

df["timestamp"] = pd.to_datetime(
    df["date"].str.strip() + " " + df["time"].str.strip(),
    format="%m-%d-%Y %H:%M",
    errors="coerce"
)

invalid_timestamps = int(df["timestamp"].isna().sum())

# Keep records with valid timestamps and event codes
events = df[
    df["timestamp"].notna() &
    df["code_num"].notna()
].copy()

GLUCOSE_CODES = [48, 57, 58, 59, 60, 61, 62, 63, 64]

feature_rows = []

def rolling_feature(patient, target_ns, code, hours, kind="count"):

    selected = patient[patient["code_num"] == code]

    event_times = selected["timestamp"].astype("int64").to_numpy()

    if len(event_times) == 0:
        return np.zeros(len(target_ns), dtype=float)

    left = np.searchsorted(
        event_times,
        target_ns - int(hours * 60 * 60 * 1e9),
        side="left"
    )

    right = np.searchsorted(
        event_times,
        target_ns,
        side="left"
    )

    if kind == "sum":
        values = pd.to_numeric(
            selected["value_num"], errors="coerce"
        ).fillna(0).to_numpy(dtype=float)
    else:
        values = np.ones(len(event_times), dtype=float)

    prefix = np.concatenate([
        [0.0],
        np.cumsum(values)
    ])

    return prefix[right] - prefix[left]


print("Building patient-wise features...")

for patient_id, patient in events.groupby("patient_id", sort=False):

    patient = patient.sort_values(
        "timestamp", kind="mergesort"
    ).reset_index(drop=True)

    glucose = patient[
        patient["code_num"].isin(GLUCOSE_CODES) &
        patient["value_num"].notna() &
        (patient["value_num"] > 0)
    ].copy()

    if glucose.empty:
        continue

    target_times = glucose["timestamp"].astype("int64").to_numpy()
    target_values = glucose["value_num"].to_numpy(dtype=float)
    target_codes = glucose["code_num"].to_numpy(dtype=int)

    glucose_times = target_times
    previous_count = np.searchsorted(
        glucose_times,
        target_times,
        side="left"
    )

    # Previous glucose history
    history = {}

    for lag in [1, 2, 3]:

        indices = previous_count - lag
        values = np.full(len(glucose), np.nan)

        valid = indices >= 0
        values[valid] = target_values[indices[valid]]

        history[f"previous_glucose_{lag}"] = values

    # Time since previous glucose
    previous_indices = previous_count - 1

    minutes = np.full(len(glucose), np.nan)

    valid = previous_indices >= 0

    minutes[valid] = (
        target_times[valid] -
        glucose_times[previous_indices[valid]]
    ) / 60e9

    # Time features
    timestamps = glucose["timestamp"]

    base = {
        "patient_id": patient_id,
        "timestamp": timestamps.astype(str).to_numpy(),
        "target_glucose": target_values,
        **history,
        "minutes_since_previous_glucose": minutes,
        "hour": timestamps.dt.hour.to_numpy(),
        "day_of_week": timestamps.dt.dayofweek.to_numpy(),
        "month": timestamps.dt.month.to_numpy()
    }

    # Insulin features
    base["regular_insulin_6h"] = rolling_feature(
        patient, target_times, 33, 6, "sum"
    )

    base["nph_insulin_14h"] = rolling_feature(
        patient, target_times, 34, 14, "sum"
    )

    base["ultralente_insulin_30h"] = rolling_feature(
        patient, target_times, 35, 30, "sum"
    )

    # Meal features
    base["meal_typical_6h"] = rolling_feature(
        patient, target_times, 66, 6
    )

    base["meal_more_6h"] = rolling_feature(
        patient, target_times, 67, 6
    )

    base["meal_less_6h"] = rolling_feature(
        patient, target_times, 68, 6
    )

    # Exercise features
    base["exercise_typical_6h"] = rolling_feature(
        patient, target_times, 69, 6
    )

    base["exercise_more_6h"] = rolling_feature(
        patient, target_times, 70, 6
    )

    base["exercise_less_6h"] = rolling_feature(
        patient, target_times, 71, 6
    )

    # Special events
    base["hypoglycemia_events_24h"] = rolling_feature(
        patient, target_times, 65, 24
    )

    base["special_events_24h"] = rolling_feature(
        patient, target_times, 72, 24
    )

    # Measurement type
    for code in GLUCOSE_CODES:
        base[f"measurement_code_{code}"] = (
            target_codes == code
        ).astype(int)

    feature_rows.append(
        pd.DataFrame(base)
    )

    print(
        f"Completed: {patient_id} | "
        f"Glucose records: {len(glucose)}"
    )

if not feature_rows:
    raise ValueError("No glucose feature records generated.")

result = pd.concat(
    feature_rows,
    ignore_index=True
)

result = result.sort_values(
    ["patient_id", "timestamp"]
).reset_index(drop=True)

# Check generated data
numeric_features = [
    c for c in result.columns
    if c not in [
        "patient_id",
        "timestamp",
        "target_glucose"
    ]
]

if np.isinf(
    result[numeric_features].to_numpy(dtype=float)
).any():
    raise ValueError("Infinite values detected.")

# Save new dataset
output_file = OUTPUT / "ml_features_cleaned.csv"

result.to_csv(
    output_file,
    index=False
)

# Save feature list
with open(
    OUTPUT / "cleaned_feature_list.json",
    "w"
) as f:
    json.dump(numeric_features, f, indent=4)

# Summary
summary = {
    "cleaned_source_records": int(len(df)),
    "invalid_timestamp_records": invalid_timestamps,
    "usable_event_records": int(len(events)),
    "total_feature_samples": int(len(result)),
    "unique_patients": int(result["patient_id"].nunique()),
    "number_of_features": int(len(numeric_features)),
    "missing_previous_glucose_1": int(
        result["previous_glucose_1"].isna().sum()
    ),
    "missing_previous_glucose_2": int(
        result["previous_glucose_2"].isna().sum()
    ),
    "missing_previous_glucose_3": int(
        result["previous_glucose_3"].isna().sum()
    ),
    "target_minimum": float(result["target_glucose"].min()),
    "target_maximum": float(result["target_glucose"].max())
}

with open(
    OUTPUT / "cleaned_feature_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\n===================================")
print("CLEANED FEATURE ENGINEERING COMPLETE")
print("===================================")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved:", output_file)
print("Saved: cleaned_feature_list.json")
print("Saved: cleaned_feature_summary.json")

print("\nFIRST 5 FEATURE ROWS:")
print(result.head().to_string(index=False))
