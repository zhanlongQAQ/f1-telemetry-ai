def clean_race_laps(raw_laps):
    """Clean laps from one race session using the existing rules."""

    # Work on a copy so the original data stays unchanged.
    data = raw_laps.copy()
    data["LapTimeSeconds"] = data["LapTime"].dt.total_seconds()

    keep = (
        data["LapTimeSeconds"].notna()
        & data["LapTimeSeconds"].gt(0)
        & data["LapNumber"].gt(1)
        & data["DriverNumber"].notna()
        & data["PitInTime"].isna()
        & data["PitOutTime"].isna()
        & data["TrackStatus"].eq("1")
        & data["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
        & data["TyreLife"].gt(0)
        & data["Stint"].gt(0)
        & data["IsAccurate"].eq(True)
        & data["Deleted"].eq(False)
        & data["FastF1Generated"].eq(False)
    )

    cleaned = data.loc[keep.fillna(False)].copy()
    cleaned = cleaned.sort_values(["DriverNumber", "LapNumber"])

    return cleaned
def make_next_lap_samples(cleaned_laps):
    """Build consecutive, same-stint pairs within one race session."""

    data = cleaned_laps.sort_values(
        ["DriverNumber", "LapNumber"]
    ).copy()

    history_columns = [
        "LapNumber",
        "LapTimeSeconds",
        "TyreLife",
        "Compound",
        "Stint",
    ]

    for column in history_columns:
        data["Prev" + column] = (
            data.groupby("DriverNumber")[column].shift(1)
        )

    consecutive = data["LapNumber"].eq(data["PrevLapNumber"] + 1)
    same_stint = data["Stint"].eq(data["PrevStint"])

    return data.loc[consecutive & same_stint].copy()


def split_by_session_time(samples, cutoff_quantile=0.8):
    """Split one session using the existing time-boundary rules."""

    if not 0 < cutoff_quantile < 1:
        raise ValueError("cutoff_quantile must be between 0 and 1.")

    timed = (
        samples.dropna(subset=["LapStartTime", "Time"])
        .sort_values("LapStartTime")
        .copy()
    )

    split_time = timed["LapStartTime"].quantile(cutoff_quantile)

    train = timed.loc[
        (timed["LapStartTime"] < split_time)
        & (timed["Time"] < split_time)
    ].copy()

    valid = timed.loc[
        timed["LapStartTime"] >= split_time
    ].copy()

    if train.empty or valid.empty:
        raise ValueError("The time split produced an empty dataset.")

    split_info = {
        "missing_time_rows": len(samples) - len(timed),
        "boundary_rows": len(timed) - len(train) - len(valid),
    }

    return train, valid, split_time, split_info