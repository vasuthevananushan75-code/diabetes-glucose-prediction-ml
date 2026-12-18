from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features.csv"
MODELS = ROOT / "models"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

df = pd.read_csv(DATA)
df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)
df = df.dropna(subset=["target_glucose"]).copy()

# Load saved models
initial_bundle = joblib.load(
    MODELS / "random_forest_glucose.pkl"
)

tuned_bundle = joblib.load(
    MODELS / "random_forest_glucose_tuned_candidate.pkl"
)

features = initial_bundle["features"]

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

# Recreate exactly the same patient-wise test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

test_patients = groups.iloc[test_idx].reset_index(drop=True)

# Predictions from all three models
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

initial_model = initial_bundle["model"]
initial_pred = initial_model.predict(X_test)

tuned_model = tuned_bundle["model"]
tuned_pred = tuned_model.predict(X_test)

def evaluate(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }

results = {
    "Baseline": evaluate(y_test, baseline_pred),
    "Initial Random Forest": evaluate(y_test, initial_pred),
    "Tuned Random Forest": evaluate(y_test, tuned_pred)
}

print("\nMODEL COMPARISON")
print("----------------")

for name, metrics in results.items():
    print("\n", name)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

# Save comparison table
comparison = pd.DataFrame(results).T
comparison.to_csv(
    OUTPUT / "model_comparison.csv"
)

# Patient-wise analysis
patient_results = pd.DataFrame({
    "patient_id": test_patients,
    "actual": y_test.reset_index(drop=True),
    "predicted": tuned_pred
})

patient_results["error"] = (
    patient_results["actual"] -
    patient_results["predicted"]
)

patient_results["absolute_error"] = (
    patient_results["error"].abs()
)

patient_summary = patient_results.groupby(
    "patient_id"
).agg(
    samples=("actual", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
    mean_bias=("error", "mean")
).round(3).reset_index()

patient_summary = patient_summary.sort_values(
    "MAE", ascending=False
)

patient_summary.to_csv(
    OUTPUT / "patient_error_analysis.csv",
    index=False
)

patient_results.to_csv(
    OUTPUT / "detailed_test_predictions.csv",
    index=False
)

print("\nPATIENT-WISE ERROR ANALYSIS")
print("---------------------------")
print(patient_summary.to_string(index=False))

# Prediction error graph
plt.figure(figsize=(9, 6))
plt.hist(y_test.values - tuned_pred, bins=30)
plt.axvline(0, linestyle="--")
plt.xlabel("Actual - Predicted Glucose (mg/dL)")
plt.ylabel("Number of Predictions")
plt.title("Tuned Model Prediction Error Distribution")
plt.tight_layout()
plt.savefig(
    FIGURES / "detailed_error_distribution.png",
    dpi=200
)
plt.close()

# Patient MAE graph
plt.figure(figsize=(12, 6))
plt.bar(
    patient_summary["patient_id"],
    patient_summary["MAE"]
)
plt.xticks(rotation=45)
plt.xlabel("Test Patient")
plt.ylabel("Mean Absolute Error (mg/dL)")
plt.title("Prediction Error by Test Patient")
plt.tight_layout()
plt.savefig(
    FIGURES / "patient_wise_mae.png",
    dpi=200
)
plt.close()

# Model comparison graph
plt.figure(figsize=(9, 5))

comparison[["MAE", "RMSE"]].plot(kind="bar")

plt.ylabel("Error (mg/dL)")
plt.title("Model Performance Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(
    FIGURES / "model_comparison.png",
    dpi=200
)
plt.close()

with open(
    OUTPUT / "detailed_error_report.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print("\nERROR ANALYSIS COMPLETED!")
print("Comparison: outputs/model_comparison.csv")
print("Patient analysis: outputs/patient_error_analysis.csv")
print("Detailed predictions: outputs/detailed_test_predictions.csv")
print("Graphs: outputs/figures/")
