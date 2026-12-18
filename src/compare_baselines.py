from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features.csv"
OOF = ROOT / "outputs" / "algorithm_oof_predictions.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

df = pd.read_csv(DATA).reset_index(drop=True)
oof = pd.read_csv(OOF)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

# Keep only rows used in the feature dataset
df = df.dropna(subset=["target_glucose"]).reset_index(drop=True)

# Extract out-of-fold predictions
rf_oof = oof[
    oof["model"] == "Random Forest"
].reset_index(drop=True)

if len(df) != len(rf_oof):
    raise ValueError("Dataset and OOF rows do not match.")

if not df["patient_id"].astype(str).equals(
    rf_oof["patient_id"].astype(str)
):
    raise ValueError("Patient order mismatch.")

if not np.allclose(
    df["target_glucose"].to_numpy(),
    rf_oof["actual_glucose"].to_numpy()
):
    raise ValueError("Actual target values do not match.")

y = df["target_glucose"].to_numpy()

predictions = {}

# Simple baseline 1
predictions["Previous Reading"] = (
    df["previous_glucose_1"].to_numpy()
)

# Simple baseline 2
predictions["Average of Previous 3"] = (
    df[
        [
            "previous_glucose_1",
            "previous_glucose_2",
            "previous_glucose_3"
        ]
    ].mean(axis=1).to_numpy()
)

# Existing machine learning OOF predictions
for model_name in oof["model"].unique():

    model_data = oof[
        oof["model"] == model_name
    ].reset_index(drop=True)

    if len(model_data) != len(df):
        raise ValueError(
            f"Prediction count mismatch: {model_name}"
        )

    predictions[model_name] = (
        model_data["predicted_glucose"].to_numpy()
    )

# Evaluate all methods
results = []

for name, pred in predictions.items():

    results.append({
        "Method": name,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred)
    })

comparison = pd.DataFrame(results)
comparison = comparison.sort_values("MAE")

print("\n========== PREDICTION METHOD COMPARISON ==========")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

comparison.to_csv(
    OUTPUT / "prediction_method_comparison.csv",
    index=False
)

# Create comparison graph
plt.figure(figsize=(11, 6))

plt.bar(
    comparison["Method"],
    comparison["MAE"]
)

plt.xlabel("Prediction Method")
plt.ylabel("MAE (mg/dL)")
plt.title("ML Models vs Previous Glucose Baselines")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    FIGURES / "prediction_method_comparison.png",
    dpi=200
)

plt.close()

print("\nBEST METHOD BY MAE:")
print(comparison.iloc[0]["Method"])

print("\nCOMPARISON COMPLETED!")
print("Saved: outputs/prediction_method_comparison.csv")
print("Saved: outputs/figures/prediction_method_comparison.png")
