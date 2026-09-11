import unittest

import pandas as pd

from lap_pipeline import (
    clean_race_laps,
    make_next_lap_samples,
    split_by_session_time,
)


class LapPipelineTests(unittest.TestCase):
    def test_cleaning_filters_and_preserves_input(self):
        raw = pd.DataFrame({
            "DriverNumber": ["1"] * 6,
            "LapNumber": [1, 2, 3, 4, 5, 6],
            "LapTime": pd.to_timedelta(
                [90, 90, 90, 90, None, 90], unit="s"
            ),
            "PitInTime": pd.to_timedelta(
                [None, None, 270, None, None, None], unit="s"
            ),
            "PitOutTime": pd.to_timedelta([None] * 6, unit="s"),
            "TrackStatus": ["1", "1", "1", "4", "1", "1"],
            "Compound": ["MEDIUM"] * 6,
            "TyreLife": [1, 2, 3, 4, 5, 6],
            "Stint": [1] * 6,
            "IsAccurate": [True] * 6,
            "Deleted": [False] * 6,
            "FastF1Generated": [False] * 6,
        })
        before = raw.copy(deep=True)

        cleaned = clean_race_laps(raw)

        self.assertEqual(cleaned["LapNumber"].tolist(), [2, 6])
        self.assertEqual(cleaned["LapTimeSeconds"].tolist(), [90.0, 90.0])
        pd.testing.assert_frame_equal(raw, before)

    def test_pairs_do_not_cross_gaps_stints_or_drivers(self):
        cleaned = pd.DataFrame({
            "DriverNumber": ["1"] * 5 + ["2"] * 2,
            "LapNumber": [2, 3, 5, 6, 7, 2, 3],
            "LapTimeSeconds": [90.0] * 7,
            "TyreLife": [2, 3, 5, 1, 2, 2, 3],
            "Compound": ["MEDIUM"] * 7,
            "Stint": [1, 1, 1, 2, 2, 1, 1],
        }).iloc[[6, 2, 0, 5, 4, 1, 3]].copy()
        before = cleaned.copy(deep=True)

        samples = make_next_lap_samples(cleaned)

        actual = list(zip(
            samples["DriverNumber"],
            samples["PrevLapNumber"],
            samples["LapNumber"],
        ))
        self.assertEqual(actual, [
            ("1", 2.0, 3),
            ("1", 6.0, 7),
            ("2", 2.0, 3),
        ])
        pd.testing.assert_frame_equal(cleaned, before)

    def test_time_split_excludes_boundary_and_missing_time(self):
        samples = pd.DataFrame({
            "LapStartTime": pd.to_timedelta(
                [10, 20, 30, 40, None], unit="s"
            ),
            "Time": pd.to_timedelta([19, 26, 39, 49, 60], unit="s"),
        })
        before = samples.copy(deep=True)

        train, valid, cutoff, info = split_by_session_time(
            samples, cutoff_quantile=0.5
        )

        self.assertEqual(cutoff.value, 25 * 1_000_000_000)
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(valid.index.tolist(), [2, 3])
        self.assertEqual(info, {
            "missing_time_rows": 1,
            "boundary_rows": 1,
        })
        pd.testing.assert_frame_equal(samples, before)

    def test_invalid_quantile_is_rejected(self):
        for quantile in [0, 1, -0.1, 1.1]:
            with self.subTest(quantile=quantile):
                with self.assertRaises(ValueError):
                    split_by_session_time(
                        pd.DataFrame(), cutoff_quantile=quantile
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)