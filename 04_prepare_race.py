from pathlib import Path

import fastf1

from lap_pipeline import (
    clean_race_laps,
    make_next_lap_samples,
    split_by_session_time,
)

YEAR = 2026
EVENT_NAME = "Chinese Grand Prix"
SESSION_CODE = "R"

project_dir = Path(__file__).resolve().parent
cache_dir = project_dir / "cache"
cache_dir.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(cache_dir))

session = fastf1.get_session(YEAR, EVENT_NAME, SESSION_CODE)

# Event names use fuzzy matching, so verify the selected event.
if session.event["EventName"] != EVENT_NAME:
    raise ValueError(
        f"Unexpected event selected: {session.event['EventName']}"
    )

session.load(
    laps=True,
    telemetry=False,
    weather=False,
    messages=True,
)

raw_laps = session.laps.copy()

if raw_laps.empty:
    raise ValueError("No lap records were loaded.")

# Keep the source session identifiable for later exports.
raw_laps["Season"] = YEAR
raw_laps["RoundNumber"] = int(session.event["RoundNumber"])
raw_laps["SessionCode"] = SESSION_CODE

key_columns = ["DriverNumber", "LapNumber"]

if raw_laps[key_columns].isna().any().any():
    raise ValueError("Some driver/lap identifiers are missing.")

if raw_laps.duplicated(key_columns).any():
    raise ValueError("Duplicate driver/lap records were found.")

# Reuse the three functions already checked on Australia.
clean_laps = clean_race_laps(raw_laps)
samples = make_next_lap_samples(clean_laps)

if samples.empty:
    raise ValueError("No eligible consecutive lap pairs remain.")

train_data, valid_data, cutoff, split_info = (
    split_by_session_time(samples)
)

# Check the pairing and time boundaries.
assert samples["LapNumber"].eq(
    samples["PrevLapNumber"] + 1
).all(), "A pair skips a lap."

assert samples["Stint"].eq(
    samples["PrevStint"]
).all(), "A pair crosses a tyre stint."

assert train_data["Time"].lt(cutoff).all(), (
    "A training target finishes too late."
)
assert valid_data["LapStartTime"].ge(cutoff).all(), (
    "A validation target starts too early."
)

print("\nRace preparation summary:")
print("Season:", YEAR)
print("Event:", session.event["EventName"])
print("Round:", int(session.event["RoundNumber"]))
print("Session:", session.name)
print("Raw laps:", len(raw_laps))
print("Missing lap times:", raw_laps["LapTime"].isna().sum())
print("Clean laps:", len(clean_laps))
print("Drivers after cleaning:", clean_laps["DriverNumber"].nunique())
print("Consecutive lap pairs:", len(samples))
print("Cutoff:", cutoff)
print("Training samples:", len(train_data))
print("Validation samples:", len(valid_data))
print("Boundary samples excluded:", split_info["boundary_rows"])
print("Missing-time samples excluded:", split_info["missing_time_rows"])
print("PASS: pairing and time-boundary checks")
# ===== Inspect the warning-related records =====

import pandas as pd

warning_rows = []

for driver_number in ["81", "1", "5", "23", "12"]:
    driver_raw = raw_laps.loc[
        raw_laps["DriverNumber"].eq(driver_number)
    ]

    warning_rows.append({
        "DriverNumber": driver_number,
        "RawLaps": len(driver_raw),
        "AccurateLaps": int(driver_raw["IsAccurate"].eq(True).sum()),
        "CleanLaps": int(
            clean_laps["DriverNumber"].eq(driver_number).sum()
        ),
        "TrainingPairs": int(
            train_data["DriverNumber"].eq(driver_number).sum()
        ),
        "ValidationPairs": int(
            valid_data["DriverNumber"].eq(driver_number).sum()
        ),
    })

print("\nWarning-related driver records:")
print(pd.DataFrame(warning_rows).to_string(index=False))

# Neither the target nor its previous lap may lack a lap time.
time_columns = ["LapTimeSeconds", "PrevLapTimeSeconds"]
assert samples[time_columns].notna().all().all()

print("\nPASS: target and previous-lap times are present")

driver_12_tail = (
    raw_laps.loc[raw_laps["DriverNumber"].eq("12")]
    .sort_values("LapNumber")
    .tail(3)
)

print("\nDriver 12 - last three recorded laps:")
print(
    driver_12_tail[
        ["LapNumber", "LapTime", "Time", "IsAccurate", "FastF1Generated"]
    ].to_string(index=False)
)

print("\nRecorded session finish messages:")
print(
    session.session_status.loc[
        session.session_status["Status"].eq("Finished"),
        ["Time", "Status"],
    ].to_string(index=False)
)
# ===== Compare baseline and Random Forest on China =====

from datetime import datetime, timezone

from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from lap_models import FEATURE_COLUMNS, make_random_forest_model

X_train = train_data[FEATURE_COLUMNS]
y_train = train_data["LapTimeSeconds"]

X_valid = valid_data[FEATURE_COLUMNS]
y_valid = valid_data["LapTimeSeconds"]

china_model = make_random_forest_model()
china_model.fit(X_train, y_train)

china_results = valid_data.copy()
china_results["BaselineSeconds"] = china_results["PrevLapTimeSeconds"]
china_results["ForestSeconds"] = china_model.predict(X_valid)

score_rows = []

for name, train_predictions, valid_predictions in [
    (
        "Baseline",
        train_data["PrevLapTimeSeconds"],
        china_results["BaselineSeconds"],
    ),
    (
        "RF fixed settings",
        china_model.predict(X_train),
        china_results["ForestSeconds"],
    ),
]:
    score_rows.append({
        "Model": name,
        "TrainMAE": mean_absolute_error(y_train, train_predictions),
        "ValidMAE": mean_absolute_error(y_valid, valid_predictions),
        "ValidRMSE": root_mean_squared_error(y_valid, valid_predictions),
    })

china_comparison = pd.DataFrame(score_rows)

print("\nChina model comparison - errors in seconds:")
print("Training samples:", len(train_data))
print("Validation samples:", len(china_results))
print(china_comparison.round(6).to_string(index=False))

baseline_mae = score_rows[0]["ValidMAE"]
forest_mae = score_rows[1]["ValidMAE"]

if baseline_mae > 0:
    reduction = (baseline_mae - forest_mae) / baseline_mae * 100
    print(f"MAE reduction versus baseline: {reduction:+.1f}%")
else:
    print("MAE reduction: undefined because baseline MAE is zero.")

# Save full-precision scores and per-lap predictions.
run_id = datetime.now(timezone.utc).strftime(
    "china_2026_%Y%m%dT%H%M%S_%fZ"
)
results_dir = project_dir / "outputs" / "experiments" / run_id
results_dir.mkdir(parents=True, exist_ok=False)

china_comparison.to_json(
    results_dir / "model_comparison.json",
    orient="records",
    double_precision=15,
    indent=2,
)

china_results.to_json(
    results_dir / "validation_predictions.json",
    orient="records",
    date_format="iso",
    double_precision=15,
    indent=2,
)

print("\nResults saved to:", results_dir)