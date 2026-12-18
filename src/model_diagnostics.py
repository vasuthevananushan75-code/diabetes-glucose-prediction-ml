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

DATA = ROOT / "data/processed/ml_features.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
MODELS = ROOT / "models"

df = pd.read_csv(DATA)
df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)
df = df.dropna(subset=["target_glucose"]).copy()

initial = joblib.load(
    MODELS / "random_forest_glucose.pkl"
)

tuned = joblib.load(
    MODELS / "random_forest_glucose_tuned_candidate.pkl"
)

features = tuned["features"]

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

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

test_groups = groups.iloc[test_idx]

# Predictions
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

predictions = {
    "Baseline": baseline.predict(X_test),
    "Initial RF": initial["model"].predict(X_test),
    "Tuned RF": tuned["model"].predict(X_test)
}

def evaluate(actual, predicted):
    return {
        "MAE": round(mean_absolute_error(actual, predicted), 3),
        "RMSE": round(np.sqrt(mean_squared_error(actual, predicted)), 3),
        "R2": round(r2_score(actual, predicted), 4)
    }

print("\n========== MODEL COMPARISON ==========")

comparison = {}

for name, pred in predictions.items():
    comparison[name] = evaluate(y_test, pred)
    print(name, comparison[name])

# Patient verification
print("\n========== PATIENT VERIFICATION ==========")

print("Total patients:", groups.nunique())
print("Training patients:", groups.iloc[train_idx].nunique())
print("Testing patients:", test_groups.nunique())
print("Test patient IDs:", sorted(test_groups.unique()))

patient_counts = test_groups.value_counts().sort_index()

print("\nTest samples per patient:")
print(patient_counts.to_string())

# Feature importance
rf = tuned["model"].named_steps["model"]

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\n========== TOP 10 IMPORTANT FEATURES ==========")
print(importance.head(10).to_string(index=False))

importance.to_csv(
    OUTPUT / "feature_importance_report.csv",
    index=False
)

# Save comparison
pd.DataFrame(comparison).T.to_csv(
    OUTPUT / "final_model_comparison.csv"
)

# Target distribution
print("\n========== GLUCOSE DISTRIBUTION ==========")

print("Training mean:", round(y_train.mean(), 2))
print("Testing mean:", round(y_test.mean(), 2))
print("Training standard deviation:", round(y_train.std(), 2))
print("Testing standard deviation:", round(y_test.std(), 2))
print("Training range:", y_train.min(), "-", y_train.max())
print("Testing range:", y_test.min(), "-", y_test.max())

# Feature importance graph
plt.figure(figsize=(10, 7))
importance.head(10).sort_values(
    "importance"
).plot(
    x="feature",
    y="importance",
    kind="barh",
    legend=False
)

plt.title("Top 10 Random Forest Features")
plt.xlabel("Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURES / "top_10_feature_importance.png",
    dpi=200
)
plt.close()

# Test patient coverage graph
plt.figure(figsize=(12, 6))
patient_counts.plot(kind="bar")

plt.title("Test Samples by Patient")
plt.xlabel("Patient ID")
plt.ylabel("Number of Test Samples")
plt.tight_layout()

plt.savefig(
    FIGURES / "test_patient_coverage.png",
    dpi=200
)
plt.close()

print("\nDIAGNOSTICS COMPLETED!")
print("Saved: outputs/feature_importance_report.csv")
print("Saved: outputs/final_model_comparison.csv")
print("Saved: outputs/figures/top_10_feature_importance.png")
print("Saved: outputs/figures/test_patient_coverage.png")
