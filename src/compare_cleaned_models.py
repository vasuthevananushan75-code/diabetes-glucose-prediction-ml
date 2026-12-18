from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features_cleaned.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(exist_ok=True, parents=True)
FIGURES.mkdir(exist_ok=True, parents=True)

print("\nLOADING CLEANED DATASET...")

df = pd.read_csv(DATA)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(subset=["target_glucose"]).copy()

# Fair comparison: use rows with 3 previous glucose readings
history_cols = [
    "previous_glucose_1",
    "previous_glucose_2",
    "previous_glucose_3"
]

eligible = df[history_cols].notna().all(axis=1)

df = df.loc[eligible].reset_index(drop=True)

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
    df[c] = pd.to_numeric(df[c], errors="coerce")

features = [
    c for c in features
    if df[c].notna().any()
]

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

print("\nDATASET INFORMATION")
print("-------------------")
print("Samples:", len(df))
print("Patients:", groups.nunique())
print("Features:", len(features))

if groups.nunique() < 5:
    raise ValueError("At least 5 patients are required.")

# Models
models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=4,
        max_features=0.5,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150,
        min_samples_leaf=4,
        max_features=0.5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=4,
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42
    )
}

cv = GroupKFold(n_splits=5)

method_names = [
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "Hist Gradient Boosting",
    "Baseline Median",
    "Previous Reading",
    "Average Previous 3"
]

oof = {
    name: np.full(len(df), np.nan)
    for name in method_names
}

fold_results = []

print("\nSTARTING 5-FOLD PATIENT-WISE VALIDATION")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    print(f"\n========== FOLD {fold}/5 ==========")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups)

    predictions = {}

    # Machine learning models
    for name, estimator in models.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", clone(estimator))
        ])

        pipeline.fit(X_train, y_train)

        predictions[name] = pipeline.predict(X_test)

    # Median baseline
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)

    predictions["Baseline Median"] = (
        baseline.predict(X_test)
    )

    # Previous reading
    predictions["Previous Reading"] = (
        X_test["previous_glucose_1"].to_numpy()
    )

    # Average previous 3
    predictions["Average Previous 3"] = (
        X_test[history_cols].mean(axis=1).to_numpy()
    )

    for name, pred in predictions.items():

        oof[name][test_idx] = pred

        fold_results.append({
            "fold": fold,
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, pred)
            ),
            "R2": r2_score(y_test, pred),
            "training_patients": len(train_groups),
            "testing_patients": len(test_groups)
        })

    print("Training patients:", len(train_groups))
    print("Testing patients:", len(test_groups))
    print("All models completed.")

# Verify predictions
for name, pred in oof.items():
    if np.isnan(pred).any():
        raise ValueError(
            f"Missing OOF predictions: {name}"
        )

# Overall results
results = []

for name, pred in oof.items():

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(
            mean_squared_error(y, pred)
        ),
        "R2": r2_score(y, pred)
    })

comparison = pd.DataFrame(results).sort_values(
    "MAE"
).reset_index(drop=True)

fold_df = pd.DataFrame(fold_results)

comparison.to_csv(
    OUTPUT / "cleaned_algorithm_comparison.csv",
    index=False
)

fold_df.to_csv(
    OUTPUT / "cleaned_algorithm_fold_results.csv",
    index=False
)

# Save predictions
prediction_df = pd.DataFrame({
    "patient_id": groups,
    "actual_glucose": y
})

for name, pred in oof.items():
    prediction_df[
        name.lower().replace(" ", "_")
    ] = pred

prediction_df.to_csv(
    OUTPUT / "cleaned_algorithm_predictions.csv",
    index=False
)

# Graph 1 - MAE
plt.figure(figsize=(12, 6))

plt.bar(
    comparison["Model"],
    comparison["MAE"]
)

plt.ylabel("MAE (mg/dL)")
plt.title("Cleaned Dataset - Model Comparison")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    FIGURES / "cleaned_model_comparison_mae.png",
    dpi=200
)
plt.close()

# Graph 2 - R2
plt.figure(figsize=(12, 6))

plt.bar(
    comparison["Model"],
    comparison["R2"]
)

plt.ylabel("R2 Score")
plt.title("Cleaned Dataset - R2 Comparison")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    FIGURES / "cleaned_model_comparison_r2.png",
    dpi=200
)
plt.close()

print("\n==========================================")
print("CLEANED DATASET MODEL COMPARISON COMPLETED")
print("==========================================")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST MODEL BY MAE:")
print(comparison.iloc[0]["Model"])

print("\nSAVED FILES:")
print("outputs/cleaned_algorithm_comparison.csv")
print("outputs/cleaned_algorithm_fold_results.csv")
print("outputs/cleaned_algorithm_predictions.csv")
print("outputs/figures/cleaned_model_comparison_mae.png")
print("outputs/figures/cleaned_model_comparison_r2.png")
