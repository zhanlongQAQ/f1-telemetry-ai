import json
from pathlib import Path

import pandas as pd


project_dir = Path(__file__).resolve().parent
experiments_dir = project_dir / "outputs" / "experiments"

runs = [
    (
        "Australia",
        "australia_2026_20260910T152729_546847Z",
        "RF original",
        149,
    ),
    (
        "China",
        "china_2026_20260911T053339_301539Z",
        "RF fixed settings",
        126,
    ),
    (
        "Japan",
        "race_2026_R03_20260911T055301_160226Z",
        "RF fixed settings",
        172,
    ),
]
rows = []

for event, run_id, rf_name, expected_count in runs:
    run_dir = experiments_dir / run_id

    scores = pd.DataFrame(
        json.loads(
            (run_dir / "model_comparison.json").read_text(
                encoding="utf-8"
            )
        )
    ).set_index("Model")

    predictions = json.loads(
        (run_dir / "validation_predictions.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(predictions) == expected_count

    baseline = scores.loc["Baseline"]
    forest = scores.loc[rf_name]

    rows.append({
        "Event": event,
        "ValidLaps": len(predictions),
        "BaselineMAE": baseline["ValidMAE"],
        "RF_MAE": forest["ValidMAE"],
        "MAE_GainPct": (
            1 - forest["ValidMAE"] / baseline["ValidMAE"]
        ) * 100,
        "RMSE_GainPct": (
            1 - forest["ValidRMSE"] / baseline["ValidRMSE"]
        ) * 100,
    })

summary = pd.DataFrame(rows)

print("Fixed-recipe comparison: within-race validation")
print("MAE is in seconds. Positive gain means RF is better.")
print(summary.round(6).to_string(index=False))
print("\nEach race was trained and validated separately.")