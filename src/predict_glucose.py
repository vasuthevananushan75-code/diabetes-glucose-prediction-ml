from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "final_glucose_model.pkl"
FEATURE_PATH = ROOT / "models" / "final_feature_list.json"

print("\n======================================")
print(" DIABETES GLUCOSE PREDICTION SYSTEM")
print("======================================")

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError("Final model not found. Train model first.")

if not FEATURE_PATH.exists():
    raise FileNotFoundError("Feature list not found.")

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as f:
    features = json.load(f)

# Expected features
expected_features = [
    "previous_glucose_1",
    "previous_glucose_2",
    "previous_glucose_3",
    "minutes_since_previous_glucose",
    "hour",
    "day_of_week",
    "month",
    "regular_insulin_6h",
    "nph_insulin_14h",
    "ultralente_insulin_30h",
    "meal_typical_6h",
    "meal_more_6h",
    "meal_less_6h",
    "exercise_typical_6h",
    "exercise_more_6h",
    "exercise_less_6h",
    "hypoglycemia_events_24h",
    "special_events_24h"
]

codes = [48, 57, 58, 59, 60, 61, 62, 63, 64]

expected_features += [
    f"measurement_code_{code}"
    for code in codes
]

if set(features) != set(expected_features):
    raise ValueError(
        "Feature mismatch! Check final_feature_list.json"
    )

print("\nModel loaded successfully!")
print("Number of features:", len(features))


def ask_number(message, minimum=0):

    while True:
        try:
            value = float(input(message))

            if not np.isfinite(value):
                print("Enter a valid finite number.")
                continue

            if value < minimum:
                print(f"Value must be at least {minimum}.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


def ask_count(message):

    while True:
        value = ask_number(message)

        if value.is_integer():
            return int(value)

        print("Please enter a whole number.")


# Input collection
data = {}

print("\n========== GLUCOSE HISTORY ==========")

data["previous_glucose_1"] = ask_number(
    "Most recent glucose reading (mg/dL): ", 0.01
)

data["previous_glucose_2"] = ask_number(
    "Second previous glucose reading (mg/dL): ", 0.01
)

data["previous_glucose_3"] = ask_number(
    "Third previous glucose reading (mg/dL): ", 0.01
)

data["minutes_since_previous_glucose"] = ask_number(
    "Minutes since previous glucose reading: ", 0.01
)

print("\n========== DATE AND TIME ==========")

while True:
    date_text = input(
        "Measurement date and time (YYYY-MM-DD HH:MM): "
    )

    try:
        measurement_time = datetime.strptime(
            date_text, "%Y-%m-%d %H:%M"
        )
        break

    except ValueError:
        print("Invalid format. Example: 2026-12-18 13:30")


data["hour"] = measurement_time.hour
data["day_of_week"] = measurement_time.weekday()
data["month"] = measurement_time.month

print("\n========== INSULIN INFORMATION ==========")

print("Enter total recorded insulin values in the dataset's units.")

data["regular_insulin_6h"] = ask_number(
    "Regular insulin total (last 6 hours): "
)

data["nph_insulin_14h"] = ask_number(
    "NPH insulin total (last 14 hours): "
)

data["ultralente_insulin_30h"] = ask_number(
    "Ultralente insulin total (last 30 hours): "
)

print("\n========== MEAL INFORMATION ==========")

data["meal_typical_6h"] = ask_count(
    "Typical meals (last 6 hours): "
)

data["meal_more_6h"] = ask_count(
    "More-than-usual meals (last 6 hours): "
)

data["meal_less_6h"] = ask_count(
    "Less-than-usual meals (last 6 hours): "
)

print("\n========== EXERCISE INFORMATION ==========")

data["exercise_typical_6h"] = ask_count(
    "Typical exercise events (last 6 hours): "
)

data["exercise_more_6h"] = ask_count(
    "More-than-usual exercise events (last 6 hours): "
)

data["exercise_less_6h"] = ask_count(
    "Less-than-usual exercise events (last 6 hours): "
)

print("\n========== SPECIAL EVENTS ==========")

data["hypoglycemia_events_24h"] = ask_count(
    "Hypoglycemia event records (last 24 hours): "
)

data["special_events_24h"] = ask_count(
    "Other special event records (last 24 hours): "
)

print("\n========== MEASUREMENT TYPE ==========")

print("Available measurement codes:")
print(codes)

while True:
    try:
        selected_code = int(
            input("Enter measurement code: ")
        )

        if selected_code in codes:
            break

        print("Choose one of the listed codes.")

    except ValueError:
        print("Enter a valid integer code.")

for code in codes:
    data[f"measurement_code_{code}"] = (
        1 if code == selected_code else 0
    )

# Create input dataframe in exact training order
input_df = pd.DataFrame(
    [[data.get(feature, np.nan) for feature in features]],
    columns=features
)

if input_df.isna().any().any():
    raise ValueError("Missing prediction input detected.")

# Prediction
prediction = float(model.predict(input_df)[0])

if not np.isfinite(prediction):
    raise ValueError("Model returned an invalid prediction.")

print("\n======================================")
print("          PREDICTION RESULT")
print("======================================")

print(f"\nPredicted glucose: {prediction:.2f} mg/dL")

print("\nModel: Random Forest Regressor")
print("Input features:", len(features))

print("\nIMPORTANT:")
print("This is an experimental educational ML prediction.")
print("It is not a medical diagnosis or treatment tool.")
print("Do not use this output for insulin or medication decisions.")

print("\nPREDICTION COMPLETED!")
