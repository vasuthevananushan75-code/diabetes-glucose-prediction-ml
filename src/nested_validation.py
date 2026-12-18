from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold, GridSearchCV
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
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(exist_ok=True, parents=True)
FIGURES.mkdir(exist_ok=True, parents=True)

print("\nLOADING DATASET...")

df = pd.read_csv(DATA)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(subset=["target_glucose"]).reset_index(drop=True)

excluded = [
    "patient_id",
    "timestamp",
    "target_glucose"
]

features = [
    c for c in df.columns
    if c not in excluded
    and not c.startswith("measurement_code_")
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

print("Samples:", len(df))
print("Patients:", groups.nunique())
print("Features:", len(features))

# Outer validation
outer_cv = GroupKFold(n_splits=4)

# Inner validation
inner_cv = GroupKFold(n_splits=3)

# Four candidate combinations
parameter_grid = {
    "model__n_estimators": [100],
    "model__max_depth": [8, None],
    "model__min_samples_leaf": [2, 4],
    "model__max_features": [0.5]
}

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

methods = [
    "Random Forest",
    "Previous Reading",
    "Average Previous 3",
    "Baseline Median"
]

oof_predictions = {
    name: np.full(len(df), np.nan)
    for name in methods
}

fold_results = []
parameter_results = []

print("\nSTARTING NESTED CROSS-VALIDATION")
print("Outer folds: 4")
print("Inner folds: 3")
print("Total candidate fits: 48")

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y, groups), start=1
):

    print(f"\n========== OUTER FOLD {fold}/4 ==========")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = groups.iloc[train_idx]
    test_groups = groups.iloc[test_idx]

    assert set(train_groups).isdisjoint(set(test_groups))

    print("Training patients:", train_groups.nunique())
    print("Testing patients:", test_groups.nunique())

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="neg_mean_absolute_error",
        cv=inner_cv,
        n_jobs=1,
        verbose=1,
        refit=True
    )

    search.fit(
        X_train,
        y_train,
        groups=train_groups
    )

    best_model = search.best_estimator_

    # Random Forest prediction
    rf_pred = best_model.predict(X_test)

    # Simple baselines
    previous_pred = X_test[
        "previous_glucose_1"
    ].to_numpy()

    average_pred = X_test[
        [
            "previous_glucose_1",
            "previous_glucose_2",
            "previous_glucose_3"
        ]
    ].mean(axis=1).to_numpy()

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)

    median_pred = baseline.predict(X_test)

    predictions = {
        "Random Forest": rf_pred,
        "Previous Reading": previous_pred,
        "Average Previous 3": average_pred,
        "Baseline Median": median_pred
    }

    for name, pred in predictions.items():

        oof_predictions[name][test_idx] = pred

        fold_results.append({
            "fold": fold,
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, pred)
            ),
            "R2": r2_score(y_test, pred)
        })

    parameter_results.append({
        "fold": fold,
        "best_inner_cv_MAE": -search.best_score_,
        "best_parameters": search.best_params_,
        "training_patients": train_groups.nunique(),
        "testing_patients": test_groups.nunique()
    })

    print("Best parameters:", search.best_params_)
    print("Inner CV MAE:", round(-search.best_score_, 3))
    print("Outer test MAE:", round(
        mean_absolute_error(y_test, rf_pred), 3
    ))

# Check every sample received exactly one outer prediction
for name, pred in oof_predictions.items():
    if np.isnan(pred).any():
        raise ValueError(
            f"Missing out-of-fold predictions for {name}"
        )

# Overall pooled OOF evaluation
summary = []

for name, pred in oof_predictions.items():

    summary.append({
        "Model": name,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred)
    })

summary_df = pd.DataFrame(summary).sort_values("MAE")

print("\n========== NESTED CV FINAL RESULTS ==========")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save reports
summary_df.to_csv(
    OUTPUT / "nested_cv_summary.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    OUTPUT / "nested_cv_fold_results.csv",
    index=False
)

with open(
    OUTPUT / "nested_cv_best_parameters.json",
    "w"
) as f:
    json.dump(parameter_results, f, indent=4)

# Save predictions
prediction_data = pd.DataFrame({
    "patient_id": groups,
    "actual_glucose": y
})

for name, pred in oof_predictions.items():
    prediction_data[
        name.lower().replace(" ", "_")
    ] = pred

prediction_data.to_csv(
    OUTPUT / "nested_cv_predictions.csv",
    index=False
)

# Plot model comparison
plt.figure(figsize=(10, 6))

plt.bar(
    summary_df["Model"],
    summary_df["MAE"]
)

plt.ylabel("MAE (mg/dL)")
plt.title("Nested Patient-wise Cross Validation")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    FIGURES / "nested_cv_comparison.png",
    dpi=200
)

plt.close()

print("\nNESTED CROSS-VALIDATION COMPLETED!")
print("Summary: outputs/nested_cv_summary.csv")
print("Fold results: outputs/nested_cv_fold_results.csv")
print("Parameters: outputs/nested_cv_best_parameters.json")
print("Predictions: outputs/nested_cv_predictions.csv")
print("Graph: outputs/figures/nested_cv_comparison.png")
