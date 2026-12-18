from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "ml_features.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"

df = pd.read_csv(DATA)

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

df = df.dropna(subset=["target_glucose"]).reset_index(drop=True)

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

splitter = GroupShuffleSplit(
    n_splits=10,
    test_size=0.20,
    random_state=2026
)

results = []

print("\nSTARTING 10 PATIENT-WISE VALIDATION SPLITS")

for split_no, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_patients = set(groups.iloc[train_idx])
    test_patients = set(groups.iloc[test_idx])

    assert train_patients.isdisjoint(test_patients)

    # Baseline: Previous reading
    predictions = {
        "Previous Reading":
            X_test["previous_glucose_1"].to_numpy(),

        "Average Previous 3":
            X_test[
                [
                    "previous_glucose_1",
                    "previous_glucose_2",
                    "previous_glucose_3"
                ]
            ].mean(axis=1).to_numpy()
    }

    # Baseline median
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    predictions["Baseline Median"] = baseline.predict(X_test)

    # Tuned Random Forest
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=150,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=4,
            max_features=0.5,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    predictions["Random Forest"] = model.predict(X_test)

    for name, pred in predictions.items():

        results.append({
            "split": split_no,
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred),
            "training_patients": len(train_patients),
            "testing_patients": len(test_patients)
        })

    print(
        f"Split {split_no}/10 completed | "
        f"Train patients: {len(train_patients)} | "
        f"Test patients: {len(test_patients)}"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "repeated_validation_results.csv",
    index=False
)

summary = results_df.groupby("model").agg(
    mean_MAE=("MAE", "mean"),
    std_MAE=("MAE", "std"),
    mean_RMSE=("RMSE", "mean"),
    std_RMSE=("RMSE", "std"),
    mean_R2=("R2", "mean"),
    std_R2=("R2", "std")
).round(4).sort_values("mean_MAE")

summary.to_csv(
    OUTPUT / "repeated_validation_summary.csv"
)

print("\n========== REPEATED VALIDATION SUMMARY ==========")
print(summary.to_string())

# MAE comparison graph
plt.figure(figsize=(10, 6))

plt.bar(
    summary.index,
    summary["mean_MAE"],
    yerr=summary["std_MAE"],
    capsize=5
)

plt.ylabel("Mean MAE (mg/dL)")
plt.title("10-Split Patient-wise Validation")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    FIGURES / "repeated_validation_mae.png",
    dpi=200
)

plt.close()

print("\nREPEATED VALIDATION COMPLETED!")
print("Results: outputs/repeated_validation_results.csv")
print("Summary: outputs/repeated_validation_summary.csv")
print("Graph: outputs/figures/repeated_validation_mae.png")
