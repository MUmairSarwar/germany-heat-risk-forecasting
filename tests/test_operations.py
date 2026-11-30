import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from heatrisk.features import build_supervised, WEATHER_COLUMNS
from heatrisk.modeling import _conformal_radius, train_bundle, predict
from heatrisk.monitoring import replay, run, summarize, validate_predictions


def predictions(n=150):
    dates = pd.date_range("2025-01-01", periods=n)
    observed = 25 + 8 * np.sin(np.arange(n) / 15)
    point = observed + np.sin(np.arange(n))
    return pd.DataFrame({
        "target_date": dates, "observed_tmax_c": observed, "predicted_tmax_c": point,
        "lower_80_c": point - 2, "upper_80_c": point + 2,
        "observed_hot_day": (observed >= 30).astype(int),
        "hot_day_probability": np.clip((point - 20) / 15, 0, 1),
        "predicted_hot_day": (point >= 30).astype(int),
    })


class CalendarTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2025-01-01", periods=40)
        self.daily = pd.DataFrame({c: np.arange(40, dtype=float) for c in WEATHER_COLUMNS},
                                  index=dates)

    def test_missing_date_is_not_relabelled_tomorrow(self):
        daily = self.daily.drop(pd.Timestamp("2025-01-21"))
        rows = build_supervised(daily, drop_unlabeled=False)
        self.assertTrue(pd.isna(rows.loc["2025-01-20", "target_tmax"]))
        self.assertTrue(pd.isna(rows.loc["2025-01-22", "TXK_lag_1"]))
        self.assertEqual(rows.loc["2025-01-21", "target_tmax"], 21.)

    def test_duplicate_dates_fail(self):
        with self.assertRaises(ValueError):
            build_supervised(pd.concat([self.daily, self.daily.iloc[:1]]))

    def test_nondaily_index_fails(self):
        daily = self.daily.copy()
        daily.index = daily.index + pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):
            build_supervised(daily)

    def test_future_values_do_not_change_past_features(self):
        changed = self.daily.copy()
        changed.loc["2025-01-30":, :] = 99
        before = build_supervised(self.daily, drop_unlabeled=False)
        after = build_supervised(changed, drop_unlabeled=False)
        cols = [c for c in before if not c.startswith("target_")]
        pd.testing.assert_frame_equal(before.loc[:"2025-01-29", cols],
                                      after.loc[:"2025-01-29", cols])


class CalibrationTests(unittest.TestCase):
    def test_train_predict_pipeline_with_missing_persistence(self):
        dates = pd.date_range("2020-01-01", periods=1000)
        temp = 22 + 12 * np.sin(np.arange(1000) / 30)
        daily = pd.DataFrame({c: temp.copy() for c in WEATHER_COLUMNS}, index=dates)
        supervised = build_supervised(daily)
        train = supervised.iloc[:650]
        validation = supervised.iloc[650:850].copy()
        validation.iloc[0, validation.columns.get_loc("current_TXK")] = np.nan
        bundle, scores = train_bundle(train, validation)
        output = predict(bundle, supervised.iloc[850:])
        self.assertTrue(np.isfinite(output.predicted_tmax_c).all())
        self.assertTrue(np.isfinite(scores["persistence"]))
        self.assertTrue(output.hot_day_probability.between(0, 1).all())

    def test_exact_order_statistic(self):
        self.assertEqual(_conformal_radius(np.arange(1, 11), .8), 9.)

    def test_empty_nonfinite_and_insufficient_residuals_fail(self):
        for values in [[], [np.nan], [np.inf], [[1, 2]], [1]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                _conformal_radius(np.asarray(values), .8)


class MonitoringTests(unittest.TestCase):
    def test_own_and_future_labels_cannot_change_issued_radius(self):
        source = predictions()
        before = replay(source)
        source.loc[100:, "observed_tmax_c"] += 10
        source["observed_hot_day"] = (source.observed_tmax_c >= 30).astype(int)
        after = replay(source)
        pd.testing.assert_series_equal(before.loc[:101, "adaptive_radius_c"],
                                       after.loc[:101, "adaptive_radius_c"])
        self.assertLess(before.loc[100, "history_last_date"], before.loc[100, "issue_date"])

    def test_gap_uses_calendar_window(self):
        source = predictions().drop(index=range(70, 120))
        result = replay(source)
        self.assertLess(result.iloc[-1].history_days, 90)

    def test_warmup_not_counted_as_failure(self):
        result = replay(predictions())
        self.assertTrue(result.loc[:30, "adaptive_covered"].isna().all())
        self.assertTrue(result.loc[31:, "adaptive_covered"].notna().all())

    def test_stale_archive_is_flagged(self):
        summary, _ = summarize(predictions(), as_of="2026-11-30")
        self.assertIn("STALE_EVALUATION_DATA", summary["alerts"])
        self.assertEqual(summary["rows"], 150)

    def test_future_as_of_rejected(self):
        with self.assertRaises(ValueError):
            summarize(predictions(), as_of="2025-01-01")

    def test_invalid_values_rejected(self):
        mutations = [
            ("hot_day_probability", 1.1), ("observed_tmax_c", np.inf),
            ("observed_hot_day", 3), ("predicted_hot_day", .5),
            ("lower_80_c", 100), ("observed_hot_day", 1),
        ]
        for col, value in mutations:
            frame = predictions()
            frame[col] = frame[col].astype(float)
            frame.loc[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                validate_predictions(frame)

    def test_duplicate_dates_rejected(self):
        frame = predictions()
        frame.loc[1, "target_date"] = frame.loc[0, "target_date"]
        with self.assertRaises(ValueError):
            validate_predictions(frame)

    def test_invalid_settings_rejected(self):
        for kwargs in [{"window_days": 0}, {"min_history": 2}, {"label_delay_days": 0},
                       {"window_days": True}, {"min_history": 100}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replay(predictions(), **kwargs)

    def test_planning_trigger_does_not_use_observed_label(self):
        frame = predictions()
        before = replay(frame)
        frame.observed_tmax_c += 5
        frame.observed_hot_day = (frame.observed_tmax_c >= 30).astype(int)
        after = replay(frame)
        pd.testing.assert_series_equal(before.planning_review, after.planning_review)

    def test_output_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            predictions().to_csv(path / "input.csv", index=False)
            report = run(path / "input.csv", path / "report", "2025-05-31")
            self.assertEqual(report["rows"], 150)
            for name in ["summary.json", "replay.csv", "monthly.csv", "reliability.csv",
                         "decision_scenarios.csv", "monitoring.svg", "executive_report.md"]:
                self.assertTrue((path / "report" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
