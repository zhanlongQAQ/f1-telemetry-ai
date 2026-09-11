# F1 Next-Lap Prediction — 2026

An exploratory Python project using public Formula 1 data through FastF1.

The main benchmark evaluates whether a fixed Random Forest model improves
next-lap time prediction over a simple previous-lap baseline. Separate
Australia experiments explore public telemetry features.

## Method

- Predict the next lap using information from the previous completed lap.
- Use four features: previous lap time, tyre age, tyre compound and lap number.
- Retain eligible consecutive laps from the same driver and tyre stint.
- Exclude pit laps, non-green laps and records that fail the cleaning rules.
- Fit preprocessing and the Random Forest on training data only.

Each race is trained and validated separately.

The time cutoff is the 80th percentile of eligible target-lap start times.
Training targets must start and finish before the cutoff. Validation targets
start at or after it. Laps crossing the training boundary are excluded.

Validation uses observed previous-lap information, not recursive predictions
of the remainder of the race.

## Development results

MAE is measured in seconds; lower is better.

| Event | Validation laps | Previous-lap baseline | Random Forest |
|---|---:|---:|---:|
| Australia | 149 | 0.542953 | 0.502634 |
| China | 126 | 0.459365 | 0.459574 |
| Japan | 172 | 0.559110 | 0.502990 |

These are the saved runs selected in `06_compare_races.py`.
The Random Forest uses the same settings across these three runs.

The telemetry-augmented Australia model is a separate experiment and is
not included in this table.

## Limitations

- These are within-race development validations, not held-out-event tests.
- Eligibility of both laps is determined retrospectively. Results do not
  represent unrestricted live predictions of all future laps.
- Aggregate improvements are sensitive to individual laps, including
  SAI lap 48 in Australia and BOT lap 48 in Japan.
- Stronger or more consistent performance than the baseline has not yet
  been established.
- Results may change if upstream timing data or dependencies change.

This is a research prototype, not a live race-strategy system.

## Main files

- `07_run_race.py`: run the fixed benchmark for a selected season and round.
- `lap_pipeline.py`: cleaning, consecutive-lap pairing and temporal splitting.
- `lap_models.py`: feature definitions and the Random Forest factory.
- `06_compare_races.py`: compare explicitly selected saved local runs.
- `tests/test_lap_pipeline.py`: four basic pipeline tests.
- `requirements.txt`: installed package versions from the development environment.

Earlier numbered scripts retain exploratory work. Some refer to specific
local result folders.

## Environment and setup

Tested locally on Windows with Python 3.14.6.

For a new environment, run these commands from the project root in PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Use Python 3.14.6 for the recorded environment.
An existing working virtual environment can be reused.

## Run the benchmark

Example: season 2026, round 3, race session.

```powershell
.\.venv\Scripts\python.exe .\07_run_race.py --year 2026 --round 3
```

FastF1 data is cached under `cache/`.

Each successful run creates a timestamped folder under
`outputs/experiments/` containing:

- `model_comparison.json`
- `validation_predictions.json`
- `metadata.json`

The trained model object is not currently exported.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

The tests use synthetic data to check representative cleaning rules,
input preservation, driver/stint/lap boundaries, temporal splitting
and invalid cutoff settings.

Passing these tests does not establish predictive performance.
