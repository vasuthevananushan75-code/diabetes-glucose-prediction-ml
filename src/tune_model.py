from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features.csv"
MODELS = ROOT / "models"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

for folder in [MODELS, OUTPUT, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

print("\nLoading dataset...")

df = pd.read_csv(DATA)
df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)
df = df.dropna(subset=["target_glucose"]).copy()

excluded = ["patient_id", "timestamp", "target_glucose"]

features = [
    c for c in df.columns
    if c not in excluded
    and not c.startswith("measurement_code_")
]

for c in features:
    df[c] = pd.to_numeric(df[c], errors="coerce")

features = [c for c in features if df[c].notna().any()]

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

# Patient-wise holdout split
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

train_groups = groups.iloc[train_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training patients:", train_groups.nunique())
print("Testing patients:", groups.iloc[test_idx].nunique())

# Baseline
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

# Random Forest pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

# Smaller search space
params = {
    "model__n_estimators": [100, 150],
    "model__max_depth": [8, 12, None],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [2, 4],
    "model__max_features": [0.5, 0.8]
}

cv = GroupKFold(n_splits=3)

search = RandomizedSearchCV(
    pipeline,
    param_distributions=params,
    n_iter=6,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=1,
    random_state=42,
    verbose=2,
    error_score="raise"
)

print("\nStarting optimized tuning...")
print("6 candidates x 3 folds = 18 fits")

search.fit(
    X_train,
    y_train,
    groups=train_groups
)

best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("\nBest CV MAE:")
print(round(-search.best_score_, 4))

# Final holdout evaluation
pred = best_model.predict(X_test)

def metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }

baseline_results = metrics(y_test, baseline_pred)
tuned_results = metrics(y_test, pred)

print("\nBASELINE RESULTS:")
print(baseline_results)

print("\nTUNED RANDOM FOREST:")
print(tuned_results)

# Save candidate model
joblib.dump(
    {
        "model": best_model,
        "features": features
    },
    MODELS / "random_forest_glucose_tuned_candidate.pkl"
)

# Save predictions
pd.DataFrame({
    "patient_id": groups.iloc[test_idx].values,
    "actual_glucose": y_test.values,
    "predicted_glucose": pred,
    "error": y_test.values - pred
}).to_csv(
    OUTPUT / "tuned_model_predictions.csv",
    index=False
)

# Save evaluation
results = {
    "baseline": baseline_results,
    "tuned_random_forest": tuned_results,
    "best_cv_mae": float(-search.best_score_),
    "best_parameters": search.best_params_,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "training_patients": int(train_groups.nunique()),
    "testing_patients": int(groups.iloc[test_idx].nunique()),
    "features": features
}

with open(
    OUTPUT / "tuned_model_evaluation.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

# Actual vs predicted graph
plt.figure(figsize=(8, 6))
plt.scatter(y_test, pred, alpha=0.5)

low = min(y_test.min(), pred.min())
high = max(y_test.max(), pred.max())

plt.plot([low, high], [low, high], linestyle="--")
plt.xlabel("Actual Glucose")
plt.ylabel("Predicted Glucose")
plt.title("Tuned Random Forest - Actual vs Predicted")
plt.tight_layout()
plt.savefig(FIGURES / "tuned_actual_vs_predicted.png", dpi=200)
plt.close()

# Feature importance
importance = pd.Series(
    best_model.named_steps["model"].feature_importances_,
    index=features
).sort_values()

plt.figure(figsize=(10, 8))
importance.tail(15).plot(kind="barh")
plt.title("Tuned Model Feature Importance")
plt.tight_layout()
plt.savefig(FIGURES / "tuned_feature_importance.png", dpi=200)
plt.close()

print("\nTUNING COMPLETED SUCCESSFULLY!")
print("Candidate model saved.")
print("Evaluation saved.")
print("Predictions saved.")
print("Graphs saved.")
