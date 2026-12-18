from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "diabetes_all_records.csv"
OUTPUT = ROOT / "data" / "processed" / "ml_features.csv"

GLUCOSE_CODES = [48, 57, 58, 59, 60, 61, 62, 63, 64]

KNOWN_CODES = [
    33, 34, 35,
    *GLUCOSE_CODES,
    65, 66, 67, 68, 69, 70, 71, 72
]

df = pd.read_csv(
    INPUT,
    dtype="string",
    keep_default_na=False
)

df["code_num"] = pd.to_numeric(
    df["code"], errors="coerce"
)

df["value_numeric"] = pd.to_numeric(
    df["value"], errors="coerce"
)

df["timestamp"] = pd.to_datetime(
    df["date"].str.strip() + " " + df["time"].str.strip(),
    format="%m-%d-%Y %H:%M",
    errors="coerce"
)

# Keep documented events with valid timestamps
events = df[
    df["timestamp"].notna()
    & df["code_num"].isin(KNOWN_CODES)
].copy()

events = events.sort_values(
    ["patient_id", "timestamp"]
)

samples = []

for patient_id, patient_events in events.groupby("patient_id"):

    patient_events = patient_events.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    event_times = patient_events["timestamp"].to_numpy(
        dtype="datetime64[ns]"
    )

    event_codes = patient_events["code_num"].astype(int).to_numpy()

    event_values = patient_events["value_numeric"].to_numpy(
        dtype=float
    )

    glucose = patient_events[
        patient_events["code_num"].isin(GLUCOSE_CODES)
        & patient_events["value_numeric"].notna()
    ].sort_values("timestamp").reset_index(drop=True)

    glucose_times = glucose["timestamp"].to_numpy(
        dtype="datetime64[ns]"
    )

    glucose_values = glucose["value_numeric"].to_numpy(
        dtype=float
    )

    for row in glucose.itertuples(index=False):

        target_time = np.datetime64(
            row.timestamp.to_datetime64()
        )

        # Previous glucose readings only
        previous_index = np.searchsorted(
            glucose_times,
            target_time,
            side="left"
        )

        # Require 3 previous readings
        if previous_index < 3:
            continue

        # Events before the target timestamp only
        event_end = np.searchsorted(
            event_times, target_time, side="left"
        )

        start_6h = np.searchsorted(
            event_times,
            target_time - np.timedelta64(6, "h"),
            side="left"
        )

        start_14h = np.searchsorted(
            event_times,
            target_time - np.timedelta64(14, "h"),
            side="left"
        )

        start_24h = np.searchsorted(
            event_times,
            target_time - np.timedelta64(24, "h"),
            side="left"
        )

        start_30h = np.searchsorted(
            event_times,
            target_time - np.timedelta64(30, "h"),
            side="left"
        )

        codes6 = event_codes[start_6h:event_end]
        values6 = event_values[start_6h:event_end]

        codes14 = event_codes[start_14h:event_end]
        values14 = event_values[start_14h:event_end]

        codes24 = event_codes[start_24h:event_end]

        codes30 = event_codes[start_30h:event_end]
        values30 = event_values[start_30h:event_end]

        timestamp = pd.Timestamp(row.timestamp)

        features = {
            "patient_id": patient_id,
            "timestamp": timestamp,

            # Target
            "target_glucose": float(row.value_numeric),

            # Previous glucose
            "previous_glucose_1": glucose_values[previous_index - 1],
            "previous_glucose_2": glucose_values[previous_index - 2],
            "previous_glucose_3": glucose_values[previous_index - 3],

            "minutes_since_previous_glucose": float(
                (target_time - glucose_times[previous_index - 1])
                / np.timedelta64(1, "m")
            ),

            # Time features
            "hour": timestamp.hour,
            "day_of_week": timestamp.dayofweek,
            "month": timestamp.month,

            # Insulin features
            "regular_insulin_6h": float(
                np.nansum(values6[codes6 == 33])
            ),

            "nph_insulin_14h": float(
                np.nansum(values14[codes14 == 34])
            ),

            "ultralente_insulin_30h": float(
                np.nansum(values30[codes30 == 35])
            ),

            # Meal features
            "meal_typical_6h": int(np.sum(codes6 == 66)),
            "meal_more_6h": int(np.sum(codes6 == 67)),
            "meal_less_6h": int(np.sum(codes6 == 68)),

            # Exercise features
            "exercise_typical_6h": int(np.sum(codes6 == 69)),
            "exercise_more_6h": int(np.sum(codes6 == 70)),
            "exercise_less_6h": int(np.sum(codes6 == 71)),

            # Other events
            "hypoglycemia_events_24h": int(np.sum(codes24 == 65)),
            "special_events_24h": int(np.sum(codes24 == 72))
        }

        # Measurement type
        for code in GLUCOSE_CODES:
            features[f"measurement_code_{code}"] = int(
                int(row.code_num) == code
            )

        samples.append(features)

# Create feature dataset
feature_df = pd.DataFrame(samples)

if feature_df.empty:
    raise ValueError("No ML samples created. Check the dataset.")

feature_df = feature_df.sort_values(
    ["patient_id", "timestamp"]
).reset_index(drop=True)

feature_df.to_csv(OUTPUT, index=False)

feature_columns = [
    c for c in feature_df.columns
    if c not in ["patient_id", "timestamp", "target_glucose"]
]

print("\nFEATURE ENGINEERING COMPLETED!")
print("--------------------------------")

print("Original records:", len(df))
print("Patients represented:", feature_df["patient_id"].nunique())
print("ML samples created:", len(feature_df))
print("Input features:", len(feature_columns))

print("\nTarget: Next recorded glucose measurement")

print(
    "Missing feature values:",
    feature_df[feature_columns].isna().sum().sum()
)

print(
    "Target range:",
    feature_df["target_glucose"].min(),
    "to",
    feature_df["target_glucose"].max()
)

print("\nFirst 5 samples:")
print(feature_df.head().to_string(index=False))

print("\nSaved:", OUTPUT)
