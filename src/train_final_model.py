from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features_cleaned.csv"
MODEL_DIR = ROOT / "models"
OUTPUT = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

print("\n========== FINAL MODEL TRAINING ==========")

# Load cleaned dataset
df = pd.read_csv(DATA)

history_cols = [
    "previous_glucose_1",
    "previous_glucose_2",
    "previous_glucose_3"
]

df = df.dropna(
    subset=["target_glucose"] + history_cols
).reset_index(drop=True)

excluded = [
    "patient_id",
    "timestamp",
    "target_glucose"
]

features = [
    c for c in df.columns
    if c not in excluded
]

for c in features:
    df[c] = pd.to_numeric(
        df[c], errors="coerce"
    )

features = [
    c for c in features
    if df[c].notna().any()
]

X = df[features].replace(
    [np.inf, -np.inf], np.nan
)

y = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

groups = df["patient_id"].astype(str)

print("\nDATA INFORMATION")
print("Samples:", len(X))
print("Patients:", groups.nunique())
print("Features:", len(features))

# Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

# Hyperparameter optimization
parameter_grid = {
    "model__n_estimators": [100],
    "model__max_depth": [8, None],
    "model__min_samples_leaf": [2, 4],
    "model__max_features": [0.5]
}

cv = GroupKFold(n_splits=5)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=1,
    verbose=1,
    refit=True
)

print("\nSELECTING FINAL HYPERPARAMETERS...")
print("5-fold patient-wise validation")
print("4 parameter combinations")

search.fit(
    X,
    y,
    groups=groups
)

# Best estimator is automatically refitted on all eligible data
final_model = search.best_estimator_

print("\nBEST PARAMETERS:")
print(search.best_params_)

print("\nBEST GROUP CV MAE:")
print(round(-search.best_score_, 4))

# Save final model
model_path = MODEL_DIR / "final_glucose_model.pkl"

joblib.dump(
    final_model,
    model_path
)

# Save feature list
with open(
    MODEL_DIR / "final_feature_list.json",
    "w"
) as f:
    json.dump(features, f, indent=4)

# Save metadata
metadata = {
    "model_name": "Diabetes Glucose Prediction",
    "algorithm": "Random Forest Regressor",
    "training_samples": int(len(X)),
    "training_patients": int(groups.nunique()),
    "number_of_features": int(len(features)),
    "features": features,
    "best_parameters": search.best_params_,
    "final_tuning_group_cv_mae": float(-search.best_score_),
    "nested_cv_estimated_performance": {
        "MAE": 59.404860174094594,
        "RMSE": 75.25988358333855,
        "R2": 0.11829879331201754
    },
    "validation_method": "5-fold patient-wise nested cross-validation",
    "external_validation": False,
    "medical_use": False
}

with open(
    MODEL_DIR / "final_model_metadata.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)

# Save hyperparameter search results
cv_results = pd.DataFrame(search.cv_results_)

cv_results["mean_CV_MAE"] = -cv_results["mean_test_score"]
cv_results["std_CV_MAE"] = cv_results["std_test_score"]

cv_results[
    [
        "params",
        "mean_CV_MAE",
        "std_CV_MAE",
        "rank_test_score"
    ]
].to_csv(
    OUTPUT / "final_model_tuning_results.csv",
    index=False
)

# Save feature importance
rf = final_model.named_steps["model"]

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
}).sort_values(
    "importance", ascending=False
)

importance.to_csv(
    OUTPUT / "final_feature_importance.csv",
    index=False
)

# Reload and test saved model
print("\nTESTING SAVED MODEL...")

loaded_model = joblib.load(model_path)

sample = X.head(5)
predictions = loaded_model.predict(sample)

print("\nSAMPLE PREDICTIONS (SMOKE TEST ONLY)")

for i, prediction in enumerate(predictions):
    print(f"Sample {i+1}: {prediction:.2f} mg/dL")

assert len(predictions) == 5
assert np.isfinite(predictions).all()

print("\n===================================")
print("FINAL MODEL TRAINING COMPLETED!")
print("===================================")

print("Model:", model_path)
print("Features: models/final_feature_list.json")
print("Metadata: models/final_model_metadata.json")
print("Importance: outputs/final_feature_importance.csv")
print("Tuning: outputs/final_model_tuning_results.csv")

print("\nMODEL SAVED AND RELOADED SUCCESSFULLY!")
