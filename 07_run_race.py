import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from lap_models import FEATURE_COLUMNS, make_random_forest_model
from lap_pipeline import (
    clean_race_laps,
    make_next_lap_samples,
    split_by_session_time,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--round", type=int, required=True, dest="round_number")
    args = parser.parse_args()
    if args.round_number < 1:
        parser.error("--round must be at least 1.")

    project_dir = Path(__file__).resolve().parent
    cache_dir = project_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    session = fastf1.get_session(args.year, args.round_number, "R")
    assert int(session.event["RoundNumber"]) == args.round_number
    session.load(laps=True, telemetry=False, weather=False, messages=True)

    if not session.session_status["Status"].eq("Finished").any():
        raise ValueError("No finished-session status was found.")

    raw = session.laps.copy()
    if raw.empty:
        raise ValueError("No lap records were loaded.")

    keys = ["DriverNumber", "LapNumber"]
    assert not raw[keys].isna().any().any()
    assert not raw.duplicated(keys).any()

    raw["Season"] = args.year
    raw["RoundNumber"] = args.round_number
    raw["SessionCode"] = "R"

    clean = clean_race_laps(raw)
    samples = make_next_lap_samples(clean)
    train, valid, cutoff, split_info = split_by_session_time(samples)

    assert samples["LapNumber"].eq(samples["PrevLapNumber"] + 1).all()
    assert samples["Stint"].eq(samples["PrevStint"]).all()
    assert train["Time"].lt(cutoff).all()
    assert valid["LapStartTime"].ge(cutoff).all()

    model = make_random_forest_model()
    model.fit(train[FEATURE_COLUMNS], train["LapTimeSeconds"])

    predictions = valid.copy()
    predictions["BaselineSeconds"] = valid["PrevLapTimeSeconds"]
    predictions["ForestSeconds"] = model.predict(valid[FEATURE_COLUMNS])

    score_rows = []
    for name, train_pred, valid_pred in [
        ("Baseline", train["PrevLapTimeSeconds"], predictions["BaselineSeconds"]),
        ("RF fixed settings", model.predict(train[FEATURE_COLUMNS]),
         predictions["ForestSeconds"]),
    ]:
        score_rows.append({
            "Model": name,
            "TrainMAE": mean_absolute_error(train["LapTimeSeconds"], train_pred),
            "ValidMAE": mean_absolute_error(valid["LapTimeSeconds"], valid_pred),
            "ValidRMSE": root_mean_squared_error(
                valid["LapTimeSeconds"], valid_pred
            ),
        })

    scores = pd.DataFrame(score_rows)
    print("\nEvent:", session.event["EventName"])
    print("Clean laps:", len(clean))
    print("Consecutive lap pairs:", len(samples))
    print("Training samples:", len(train))
    print("Validation samples:", len(valid))
    print("Boundary samples excluded:", split_info["boundary_rows"])
    print("Missing-time samples excluded:", split_info["missing_time_rows"])
    print(scores.round(6).to_string(index=False))

    baseline_mae = score_rows[0]["ValidMAE"]
    if baseline_mae > 0:
        gain = (1 - score_rows[1]["ValidMAE"] / baseline_mae) * 100
        print(f"MAE reduction versus baseline: {gain:+.3f}%")

    now = datetime.now(timezone.utc)
    run_id = (
        f"race_{args.year}_R{args.round_number:02d}_"
        f"{now:%Y%m%dT%H%M%S_%fZ}"
    )
    output_dir = project_dir / "outputs" / "experiments" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    for filename, table in [
        ("model_comparison.json", scores),
        ("validation_predictions.json", predictions),
    ]:
        table.to_json(
            output_dir / filename,
            orient="records",
            date_format="iso",
            double_precision=15,
            indent=2,
        )

    metadata = {
        "run_id": run_id,
        "season": args.year,
        "round": args.round_number,
        "event": str(session.event["EventName"]),
        "session": "R",
        "evaluation": "within_race_development_validation",
        "training_samples": len(train),
        "validation_samples": len(valid),
        "cutoff_session_seconds": cutoff.total_seconds(),
        "split_info": split_info,
        "features": FEATURE_COLUMNS,
        "rf_parameters": model.named_steps["regressor"].get_params(),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()