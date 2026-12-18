from pathlib import Path
import json
import numpy as np
import pandas as pd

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

DATA = ROOT / "data" / "processed" / "ml_features_cleaned.csv"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("\nLOADING CLEANED DATASET...")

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

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

print("Samples:", len(df))
print("Patients:", groups.nunique())
print("Features:", len(features))

# Nested cross-validation
outer_cv = GroupKFold(n_splits=5)
inner_cv = GroupKFold(n_splits=3)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

# Four candidate combinations
parameter_grid = {
    "model__n_estimators": [100],
    "model__max_depth": [8, None],
    "model__min_samples_leaf": [2, 4],
    "model__max_features": [0.5]
}

oof_rf = np.full(len(df), np.nan)
oof_baseline = np.full(len(df), np.nan)
oof_previous = np.full(len(df), np.nan)
oof_average = np.full(len(df), np.nan)

fold_results = []
best_parameters = []

print("\nSTARTING CLEANED NESTED VALIDATION")
print("Outer folds: 5")
print("Inner folds: 3")
print("Candidate combinations: 4")
print("Total candidate fits: 60")

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y, groups), start=1
):

    print(f"\n========== OUTER FOLD {fold}/5 ==========")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = groups.iloc[train_idx]
    test_groups = groups.iloc[test_idx]

    assert set(train_groups).isdisjoint(set(test_groups))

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

    # Outer test prediction
    rf_pred = best_model.predict(X_test)

    # Baseline
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)

    baseline_pred = baseline.predict(X_test)

    # Historical methods
    previous_pred = X_test[
        "previous_glucose_1"
    ].to_numpy()

    average_pred = X_test[
        history_cols
    ].mean(axis=1).to_numpy()

    predictions = {
        "Random Forest": rf_pred,
        "Baseline Median": baseline_pred,
        "Previous Reading": previous_pred,
        "Average Previous 3": average_pred
    }

    oof_rf[test_idx] = rf_pred
    oof_baseline[test_idx] = baseline_pred
    oof_previous[test_idx] = previous_pred
    oof_average[test_idx] = average_pred

    for name, pred in predictions.items():

        fold_results.append({
            "fold": fold,
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, pred)
            ),
            "R2": r2_score(y_test, pred),
            "training_patients": train_groups.nunique(),
            "testing_patients": test_groups.nunique()
        })

    best_parameters.append({
        "fold": fold,
        "inner_cv_mae": float(-search.best_score_),
        "best_parameters": search.best_params_
    })

    print("Best parameters:", search.best_params_)
    print("Inner CV MAE:", round(-search.best_score_, 3))
    print("Outer test MAE:", round(
        mean_absolute_error(y_test, rf_pred), 3
    ))

# Validate all predictions
all_predictions = {
    "Random Forest": oof_rf,
    "Baseline Median": oof_baseline,
    "Previous Reading": oof_previous,
    "Average Previous 3": oof_average
}

for name, pred in all_predictions.items():
    if np.isnan(pred).any():
        raise ValueError(
            f"Missing predictions: {name}"
        )

# Overall pooled OOF metrics
summary = []

for name, pred in all_predictions.items():

    summary.append({
        "Model": name,
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(
            mean_squared_error(y, pred)
        ),
        "R2": r2_score(y, pred)
    })

summary_df = pd.DataFrame(summary).sort_values("MAE")

# Save reports
summary_df.to_csv(
    OUTPUT / "cleaned_nested_cv_summary.csv",
    index=False
)

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    OUTPUT / "cleaned_nested_cv_folds.csv",
    index=False
)

with open(
    OUTPUT / "cleaned_nested_cv_parameters.json",
    "w"
) as f:
    json.dump(best_parameters, f, indent=4)

pred_df = pd.DataFrame({
    "patient_id": groups,
    "actual_glucose": y,
    "random_forest": oof_rf,
    "baseline_median": oof_baseline,
    "previous_reading": oof_previous,
    "average_previous_3": oof_average
})

pred_df.to_csv(
    OUTPUT / "cleaned_nested_cv_predictions.csv",
    index=False
)

print("\n========== FINAL NESTED CV RESULTS ==========")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOPTIMIZATION COMPLETED!")
print("Summary: outputs/cleaned_nested_cv_summary.csv")
print("Folds: outputs/cleaned_nested_cv_folds.csv")
print("Parameters: outputs/cleaned_nested_cv_parameters.json")
print("Predictions: outputs/cleaned_nested_cv_predictions.csv")
