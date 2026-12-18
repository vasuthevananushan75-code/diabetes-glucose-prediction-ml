from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "ml_features.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

for folder in [MODEL_DIR, OUTPUT_DIR, FIGURES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("\nLOADING ML DATASET...")

df = pd.read_csv(DATA_FILE)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(subset=["target_glucose"]).copy()

# Exclude identifiers, target and target-derived features
excluded = [
    "patient_id",
    "timestamp",
    "target_glucose"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded
    and not col.startswith("measurement_code_")
]

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

feature_columns = [
    col for col in feature_columns
    if df[col].notna().any()
]

X = df[feature_columns]
y = df["target_glucose"]
groups = df["patient_id"]

print("Total samples:", len(df))
print("Total patients:", groups.nunique())
print("Input features:", len(feature_columns))

# Split by patient, not by individual record
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nDATA SPLIT COMPLETED")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training patients:", groups.iloc[train_idx].nunique())
print("Testing patients:", groups.iloc[test_idx].nunique())

# Baseline model
baseline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DummyRegressor(strategy="median"))
])

baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

# Random Forest model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTRAINING RANDOM FOREST MODEL...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Evaluation
def evaluate(actual, predicted):

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }

baseline_results = evaluate(y_test, baseline_predictions)
model_results = evaluate(y_test, predictions)

print("\nBASELINE MODEL RESULTS")
for key, value in baseline_results.items():
    print(f"{key}: {value:.4f}")

print("\nRANDOM FOREST RESULTS")
for key, value in model_results.items():
    print(f"{key}: {value:.4f}")

# Save trained model
joblib.dump(
    {
        "model": model,
        "features": feature_columns
    },
    MODEL_DIR / "random_forest_glucose.pkl"
)

# Save predictions
prediction_df = pd.DataFrame({
    "patient_id": groups.iloc[test_idx].values,
    "actual_glucose": y_test.values,
    "predicted_glucose": predictions
})

prediction_df.to_csv(
    OUTPUT_DIR / "model_predictions.csv",
    index=False
)

# Save metrics
results = {
    "baseline": baseline_results,
    "random_forest": model_results,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "training_patients": int(groups.iloc[train_idx].nunique()),
    "testing_patients": int(groups.iloc[test_idx].nunique()),
    "features": feature_columns
}

with open(
    OUTPUT_DIR / "model_evaluation.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

# Graph 1: Actual vs Predicted
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.5
)

lower = min(y_test.min(), predictions.min())
upper = max(y_test.max(), predictions.max())

plt.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--"
)

plt.xlabel("Actual Glucose (mg/dL)")
plt.ylabel("Predicted Glucose (mg/dL)")
plt.title("Actual vs Predicted Glucose")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "actual_vs_predicted.png",
    dpi=200
)
plt.close()

# Graph 2: Feature Importance
rf = model.named_steps["model"]

importance = pd.Series(
    rf.feature_importances_,
    index=feature_columns
).sort_values(ascending=True)

plt.figure(figsize=(10, 8))

importance.tail(15).plot(kind="barh")

plt.xlabel("Feature Importance")
plt.title("Random Forest - Top 15 Features")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "feature_importance.png",
    dpi=200
)
plt.close()

# Graph 3: Prediction Error Distribution
errors = y_test.values - predictions

plt.figure(figsize=(8, 6))
plt.hist(errors, bins=30)

plt.xlabel("Prediction Error (mg/dL)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "prediction_errors.png",
    dpi=200
)
plt.close()

print("\nMODEL TRAINING COMPLETED!")
print("--------------------------")
print("Model saved: models/random_forest_glucose.pkl")
print("Predictions: outputs/model_predictions.csv")
print("Metrics: outputs/model_evaluation.json")
print("Graphs: outputs/figures/")

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
