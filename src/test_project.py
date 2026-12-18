from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import py_compile

ROOT = Path(__file__).resolve().parents[1]

MODEL = ROOT / "models" / "final_glucose_model.pkl"
FEATURES = ROOT / "models" / "final_feature_list.json"
METADATA = ROOT / "models" / "final_model_metadata.json"

DATA = ROOT / "data" / "processed" / "ml_features_cleaned.csv"

checks = []

def report(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    checks.append(passed)
    print(f"[{status}] {name} {detail}")

print("\n======================================")
print(" DIABETES ML PROJECT - SYSTEM TESTING")
print("======================================")

# 1. File verification
required = [
    MODEL, FEATURES, METADATA, DATA,
    ROOT / "app.py",
    ROOT / "src" / "predict_glucose.py",
    ROOT / "src" / "train_final_model.py",
    ROOT / "outputs" / "cleaned_nested_cv_summary.csv",
    ROOT / "outputs" / "final_feature_importance.csv",
    ROOT / "outputs" / "cleaned_algorithm_comparison.csv"
]

missing = [p.name for p in required if not p.exists()]

report(
    "Required project files",
    len(missing) == 0,
    f"Missing: {missing}"
)

if missing:
    raise SystemExit("Fix missing files before continuing.")

# 2. Model loading
try:
    model = joblib.load(MODEL)
    report("Final model loading", True)
except Exception as e:
    report("Final model loading", False, str(e))
    raise SystemExit(1)

# 3. Feature list
with open(FEATURES) as f:
    features = json.load(f)

report(
    "Feature list verification",
    len(features) == 27 and len(set(features)) == len(features),
    f"Features: {len(features)}"
)

report(
    "Patient leakage prevention",
    "patient_id" not in features and "timestamp" not in features
)

# 4. Metadata
with open(METADATA) as f:
    metadata = json.load(f)

report(
    "Model metadata",
    metadata.get("algorithm") == "Random Forest Regressor"
)

# 5. Dataset verification
df = pd.read_csv(DATA)

report(
    "Dataset loading",
    len(df) > 0,
    f"Records: {len(df)}"
)

report(
    "Patient identification",
    "patient_id" in df.columns
)

report(
    "Target availability",
    "target_glucose" in df.columns
)

history = [
    "previous_glucose_1",
    "previous_glucose_2",
    "previous_glucose_3"
]

required_columns = features + ["target_glucose"] + history

report(
    "Required dataset columns",
    all(c in df.columns for c in required_columns)
)

if not all(c in df.columns for c in required_columns):
    raise SystemExit("Dataset feature mismatch.")

df["target_glucose"] = pd.to_numeric(
    df["target_glucose"], errors="coerce"
)

for c in features:
    df[c] = pd.to_numeric(df[c], errors="coerce")

train_data = df.dropna(
    subset=["target_glucose"] + history
).reset_index(drop=True)

X = train_data[features].replace(
    [np.inf, -np.inf], np.nan
)

y = train_data["target_glucose"]

report(
    "Training dataset consistency",
    len(X) == metadata.get("training_samples")
    and train_data["patient_id"].nunique()
    == metadata.get("training_patients"),
    f"Samples: {len(X)}, Patients: {train_data['patient_id'].nunique()}"
)

report(
    "Feature missing-value handling",
    not X.isna().all().any(),
    f"Missing cells: {int(X.isna().sum().sum())}"
)

# 6. Model input compatibility
report(
    "Model feature compatibility",
    model.named_steps["model"].n_features_in_ == len(features)
)

# 7. Prediction test
pred = model.predict(X.head(10))

report(
    "Prediction generation",
    len(pred) == min(10, len(X))
)

report(
    "Prediction finite values",
    np.isfinite(pred).all()
)

print("\nSAMPLE PREDICTIONS:")
for i, value in enumerate(pred[:5], start=1):
    print(f"Sample {i}: {value:.2f} mg/dL")

# 8. Feature importance
importance = model.named_steps["model"].feature_importances_

report(
    "Feature importance",
    len(importance) == len(features)
    and np.isclose(importance.sum(), 1.0)
)

# 9. Evaluation report
cv = pd.read_csv(
    ROOT / "outputs" / "cleaned_nested_cv_summary.csv"
)

rf = cv[cv["Model"] == "Random Forest"]

report(
    "Nested CV evaluation report",
    len(rf) == 1 and np.isfinite(
        rf[["MAE", "RMSE", "R2"]].to_numpy()
    ).all()
)

# 10. Python syntax
python_files = [
    ROOT / "app.py",
    ROOT / "src" / "predict_glucose.py",
    ROOT / "src" / "train_final_model.py"
]

syntax_ok = True

for file in python_files:
    try:
        py_compile.compile(str(file), doraise=True)
    except Exception as e:
        syntax_ok = False
        print(file.name, e)

report("Python syntax verification", syntax_ok)

# Final summary
passed = sum(checks)
total = len(checks)

print("\n======================================")
print("          TEST SUMMARY")
print("======================================")

print(f"Passed: {passed}")
print(f"Failed: {total - passed}")
print(f"Total: {total}")

if passed == total:
    print("\nALL AUTOMATED TESTS PASSED!")
else:
    print("\nSOME TESTS FAILED - REVIEW ABOVE.")

print("======================================")
