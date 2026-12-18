from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

files = [
    p for p in DATA_DIR.rglob("*")
    if p.is_file() and re.fullmatch(
        r"data-(0[1-9]|[1-6][0-9]|70)", p.name
    )
]

files.sort(key=lambda p: int(p.stem.split("-")[1]))

if len(files) != 70:
    raise ValueError(f"Expected 70 files, found {len(files)}")

records = []

for file in files:
    df = pd.read_csv(
        file,
        sep="\t",
        header=None,
        names=["date", "time", "code", "value"],
        dtype="string",
        keep_default_na=False
    )

    df["patient_id"] = file.stem
    records.append(df)

combined = pd.concat(records, ignore_index=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

combined.to_csv(
    OUTPUT_DIR / "diabetes_all_records.csv",
    index=False
)

print("\nDATASET REGENERATED!")
print("Patient files:", len(files))
print("Unique patients:", combined["patient_id"].nunique())
print("Total records:", len(combined))
print("\nPatient IDs:")
print(sorted(combined["patient_id"].unique()))
