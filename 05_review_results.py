import json
from pathlib import Path

import pandas as pd


project_dir = Path(__file__).resolve().parent
run_dir = (
    project_dir
    / "outputs"
    / "experiments"
    / "china_2026_20260911T053339_301539Z"
)

prediction_path = run_dir / "validation_predictions.json"
records = json.loads(prediction_path.read_text(encoding="utf-8"))
results = pd.DataFrame(records)

assert len(results) == 126
assert not results.duplicated(
    ["Season", "RoundNumber", "SessionCode", "DriverNumber", "LapNumber"]
).any()

results["BaselineAbsError"] = (
    results["BaselineSeconds"] - results["LapTimeSeconds"]
).abs()

results["ForestAbsError"] = (
    results["ForestSeconds"] - results["LapTimeSeconds"]
).abs()

# Positive gain means the random forest has a smaller absolute error.
results["GainSeconds"] = (
    results["BaselineAbsError"] - results["ForestAbsError"]
)

gain = results["GainSeconds"]
tolerance = 1e-9

print("Validation samples:", len(results))
print("RF better:", int((gain > tolerance).sum()))
print("RF worse:", int((gain < -tolerance).sum()))
print("Ties:", int((gain.abs() <= tolerance).sum()))
print(f"Mean gain: {gain.mean():+.6f} seconds")

columns = [
    "Driver",
    "LapNumber",
    "BaselineAbsError",
    "ForestAbsError",
    "GainSeconds",
]

print("\nThree biggest improvements:")
print(
    results.nlargest(3, "GainSeconds")[columns]
    .round(6)
    .to_string(index=False)
)

print("\nThree biggest deteriorations:")
print(
    results.nsmallest(3, "GainSeconds")[columns]
    .round(6)
    .to_string(index=False)
)