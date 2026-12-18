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

DATA = ROOT / "data" / "processed" / "ml_features.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

print("\nLOADING DATASET...")

df = pd.read_csv(DATA)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(subset=["target_glucose"]).copy()
df = df.reset_index(drop=True)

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

for col in features:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

features = [
    c for c in features
    if df[c].notna().any()
]

X = df[features]
y = df["target_glucose"]
groups = df["patient_id"]

print("Total samples:", len(df))
print("Total patients:", groups.nunique())
print("Features:", len(features))

# Models to compare
models = {

    "Baseline": DummyRegressor(
        strategy="median"
    ),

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
        max_depth=None,
        min_samples_split=2,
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
        max_features=0.8,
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

cv = GroupKFold(n_splits=3)

all_results = []
all_predictions = []

print("\nSTARTING 3-FOLD PATIENT-WISE CROSS VALIDATION")

for name, estimator in models.items():

    print(f"\nTesting: {name}")

    oof_predictions = np.full(
        len(df), np.nan
    )

    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        train_groups = set(
            groups.iloc[train_idx]
        )

        valid_groups = set(
            groups.iloc[valid_idx]
        )

        # Prevent patient leakage
        assert train_groups.isdisjoint(valid_groups)

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", clone(estimator))
        ])

        pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        pred = pipeline.predict(
            X.iloc[valid_idx]
        )

        oof_predictions[valid_idx] = pred

        fold_mae = mean_absolute_error(
            y.iloc[valid_idx], pred
        )

        print(
            f"Fold {fold}: MAE = {fold_mae:.4f}"
        )

    if np.isnan(oof_predictions).any():
        raise ValueError("Some samples were not predicted!")

    mae = mean_absolute_error(
        y, oof_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y, oof_predictions)
    )

    r2 = r2_score(
        y, oof_predictions
    )

    all_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    all_predictions.append(
        pd.DataFrame({
            "patient_id": groups,
            "actual_glucose": y,
            "predicted_glucose": oof_predictions,
            "model": name
        })
    )

    print(
        f"Overall MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"R2: {r2:.4f}"
    )

# Comparison report
comparison = pd.DataFrame(all_results)

comparison = comparison.sort_values(
    "MAE"
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT / "algorithm_comparison.csv",
    index=False
)

# Save out-of-fold predictions
predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    OUTPUT / "algorithm_oof_predictions.csv",
    index=False
)

# MAE comparison graph
plt.figure(figsize=(10, 6))

plt.bar(
    comparison["Model"],
    comparison["MAE"]
)

plt.ylabel("MAE (mg/dL)")
plt.title("Machine Learning Algorithm Comparison")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    FIGURES / "algorithm_comparison_mae.png",
    dpi=200
)

plt.close()

# R2 comparison graph
plt.figure(figsize=(10, 6))

plt.bar(
    comparison["Model"],
    comparison["R2"]
)

plt.ylabel("R2 Score")
plt.title("Algorithm R2 Comparison")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    FIGURES / "algorithm_comparison_r2.png",
    dpi=200
)

plt.close()

print("\n========== FINAL ALGORITHM COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST MODEL BY MAE:")
print(comparison.iloc[0]["Model"])

print("\nCOMPARISON COMPLETED SUCCESSFULLY!")

print("Report: outputs/algorithm_comparison.csv")
print("Predictions: outputs/algorithm_oof_predictions.csv")
print("Graphs: outputs/figures/")
