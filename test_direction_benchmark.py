"""Regression tests for the up/down classification experiment."""

import asyncio
import unittest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd

from benchmark_direction import (
    fetch_prices_cached,
    select_past_probability_threshold,
    summarize_direction_predictions,
    walk_forward_direction,
)
from benchmark_direction_panel import (
    EXTENDED_FEATURES,
    add_extended_direction_features,
    filter_market_panel,
    make_ticker_folds,
    select_training_thresholds,
    summarize_selective_predictions,
    split_calibration_fold,
    split_panel_fold,
)
from predictor import PricePredictor


class FakeDirectionalModel:
    fitted_indexes = []

    def fit(self, x, y):
        self.fitted_indexes.append(x.index.copy())
        return self

    def predict_proba(self, x):
        return np.tile([0.49, 0.51], (len(x), 1))


class TestDirectionBenchmark(unittest.TestCase):
    def setUp(self):
        index = pd.bdate_range("2021-01-01", periods=180)
        rng = np.random.default_rng(22)
        returns = rng.normal(0.0003, 0.014, len(index))
        close = 100 * np.cumprod(1 + returns)
        self.data = pd.DataFrame({
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(10000, 50000, len(index)),
            "Sentiment_Score": 0.0,
            "Market_Return_1d": rng.normal(0, .01, len(index)),
            "Market_Return_5d": rng.normal(0, .02, len(index)),
        }, index=index)

    def test_walk_forward_purges_and_separates_five_session_labels(self):
        FakeDirectionalModel.fitted_indexes = []
        with patch("benchmark_direction.build_classifiers", return_value={"fake": FakeDirectionalModel()}):
            rows = walk_forward_direction(self.data, "TEST", 5, initial_train_sessions=80)
        predictions = pd.DataFrame(rows)
        model_rows = predictions[predictions.Model == "fake"].sort_values("Prediction_Date")
        positions = self.data.index.get_indexer(pd.to_datetime(model_rows.Prediction_Date))
        self.assertGreater(len(model_rows), 10)
        self.assertTrue(all(b - a >= 5 for a, b in zip(positions, positions[1:])))
        self.assertTrue(
            (pd.to_datetime(model_rows.Training_Label_Cutoff_Date)
             <= pd.to_datetime(model_rows.Prediction_Date)).all()
        )

        for fold, train_index in enumerate(FakeDirectionalModel.fitted_indexes, start=1):
            fold_dates = model_rows.loc[model_rows.Fold == fold, "Prediction_Date"]
            first_test = pd.Timestamp(fold_dates.min())
            # Rebuild label-end dates through the same target contract.
            prepared = PricePredictor(self.data, horizon=5)
            prepared._prepare_features()
            self.assertLessEqual(
                prepared.df.loc[train_index, "Target_Next_Date"].max(), first_test
            )

    def test_all_up_predictions_do_not_score_as_good_balanced_accuracy(self):
        predictions = pd.DataFrame({
            "Horizon_Sessions": [1] * 10,
            "Ticker": ["TEST"] * 10,
            "Model": ["always_up"] * 10,
            "Actual_Up": [1, 0] * 5,
            "Predicted_Up": [1] * 10,
        })
        summary = summarize_direction_predictions(predictions).iloc[0]
        self.assertEqual(summary.Accuracy_Pct, 50.0)
        self.assertEqual(summary.Balanced_Accuracy_Pct, 50.0)
        self.assertEqual(summary.Up_Recall_Pct, 100.0)
        self.assertEqual(summary.Down_Recall_Pct, 0.0)

    def test_adaptive_threshold_uses_only_sufficient_past_predictions(self):
        history = [(0.55, 1)] * 70 + [(0.50, 0)] * 50
        self.assertEqual(select_past_probability_threshold(history[:119]), 0.5)
        self.assertAlmostEqual(select_past_probability_threshold(history), 0.525)


class TestPriceCache(unittest.TestCase):
    def test_existing_price_cache_avoids_network_fetch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir) / "TEST.csv"
            pd.DataFrame(
                {"Close": [100.0], "Volume": [1000]},
                index=pd.DatetimeIndex(["2025-01-02"], name="Date"),
            ).to_csv(cache)
            with patch("benchmark_direction.fetch_prices", new=AsyncMock()) as fetch:
                ticker, prices = asyncio.run(fetch_prices_cached("TEST", temp_dir))

        self.assertEqual(ticker, "TEST")
        self.assertEqual(float(prices.iloc[0]["Close"]), 100.0)
        fetch.assert_not_awaited()

    def test_downloaded_prices_are_saved_for_next_run(self):
        prices = pd.DataFrame(
            {"Close": [101.0], "Volume": [1200]},
            index=pd.DatetimeIndex(["2025-01-03"], name="Date"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "benchmark_direction.fetch_prices",
                new=AsyncMock(return_value=("TEST", prices)),
            ) as fetch:
                ticker, downloaded = asyncio.run(
                    fetch_prices_cached("TEST", temp_dir)
                )
            cached = pd.read_csv(Path(temp_dir) / "TEST.csv", index_col=0)

        self.assertEqual(ticker, "TEST")
        self.assertEqual(float(downloaded.iloc[0]["Close"]), 101.0)
        self.assertEqual(float(cached.iloc[0]["Close"]), 101.0)
        fetch.assert_awaited_once_with("TEST")

    def test_cached_us_prices_normalize_daylight_saving_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir) / "TEST.csv"
            cache.write_text(
                "Date,Close\n"
                "2025-01-02 00:00:00-05:00,100\n"
                "2025-07-02 00:00:00-04:00,101\n",
                encoding="utf-8",
            )
            with patch("benchmark_direction.fetch_prices", new=AsyncMock()) as fetch:
                _, prices = asyncio.run(fetch_prices_cached("TEST", temp_dir))

        self.assertEqual(
            list(prices.index.strftime("%Y-%m-%d")),
            ["2025-01-02", "2025-07-02"],
        )
        self.assertEqual(str(prices.index.tz), "America/New_York")
        fetch.assert_not_awaited()


class TestUnseenTickerSplits(unittest.TestCase):
    def test_training_calibration_and_selective_coverage_are_reported(self):
        dates = pd.bdate_range("2020-01-01", periods=1000)
        train = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": np.arange(len(dates) - 1) % 2,
            "Feature": np.arange(len(dates) - 1, dtype=float),
        })

        class FixedProbabilityModel:
            def fit(self, x, y):
                return self

            def predict_proba(self, x):
                return np.tile([0.45, 0.55], (len(x), 1))

        with patch(
            "benchmark_direction_panel.build_classifiers",
            return_value={"fake": FixedProbabilityModel()},
        ):
            decision_threshold, confidence_thresholds = select_training_thresholds(
                train, ["Feature"], "fake", dates[-1], horizon=1
            )
        self.assertGreaterEqual(decision_threshold, 0.25)
        self.assertLessEqual(decision_threshold, 0.75)
        self.assertAlmostEqual(confidence_thresholds[0.1], 0.05)
        self.assertAlmostEqual(confidence_thresholds[0.2], 0.05)

        selective = pd.DataFrame({
            "Horizon_Sessions": [5, 5, 5, 5],
            "Model": ["selective"] * 4,
            "Ticker": ["A", "A", "B", "B"],
            "Selected": [True, False, True, False],
            "Actual_Up": [1, 0, 0, 1],
            "Predicted_Up": [1, 1, 0, 0],
            "Confidence_Threshold": [0.05] * 4,
        })
        summary = summarize_selective_predictions(selective).iloc[0]
        self.assertEqual(summary.Samples, 2)
        self.assertEqual(summary.Total_Samples, 4)
        self.assertEqual(summary.Coverage_Pct, 50.0)
        self.assertEqual(summary.Accuracy_Pct, 100.0)
        self.assertEqual(summary.Median_Ticker_Coverage_Pct, 50.0)

        one_class = selective.copy()
        one_class["Selected"] = [True, False, False, False]
        one_class["Actual_Up"] = [1, 1, 1, 1]
        one_class["Predicted_Up"] = [1, 1, 1, 1]
        one_class_summary = summarize_selective_predictions(one_class).iloc[0]
        self.assertTrue(np.isnan(one_class_summary.Balanced_Accuracy_Pct))
        self.assertEqual(one_class_summary.Median_Ticker_Coverage_Pct, 25.0)

    def test_decision_threshold_optimizes_balanced_accuracy_when_classes_are_skewed(self):
        dates = pd.bdate_range("2020-01-01", periods=1000)
        train = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": (np.arange(len(dates) - 1) % 10 != 0).astype(int),
            "Feature": np.arange(len(dates) - 1, dtype=float),
        })

        class LowConfidenceModel:
            def fit(self, x, y):
                return self

            def predict_proba(self, x):
                return np.tile([0.55, 0.45], (len(x), 1))

        with patch(
            "benchmark_direction_panel.build_classifiers",
            return_value={"fake": LowConfidenceModel()},
        ):
            decision_threshold, _ = select_training_thresholds(
                train, ["Feature"], "fake", dates[-1], horizon=1,
                target_coverages=(0.1,),
            )
        self.assertEqual(decision_threshold, 0.5)

    def test_market_filter_keeps_tickers_in_the_requested_universe(self):
        panel = pd.DataFrame({"Ticker": ["THYAO.IS", "AAPL", "NVDA"]})
        self.assertEqual(
            set(filter_market_panel(panel, "bist").Ticker), {"THYAO.IS"}
        )
        self.assertEqual(
            set(filter_market_panel(panel, "us").Ticker), {"AAPL", "NVDA"}
        )

    def test_threshold_calibration_uses_resolved_past_validation_rows(self):
        dates = pd.bdate_range("2024-01-01", periods=180)
        frame = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": np.arange(len(dates) - 1) % 2,
        })
        outer_test_start = dates[-1]
        calibration_train, calibration_valid = split_calibration_fold(
            frame, outer_test_start, horizon=5
        )
        split_date = calibration_valid.Prediction_Date.min()
        self.assertTrue(
            (calibration_train.Target_Next_Date <= split_date).all()
        )
        self.assertTrue(
            (calibration_valid.Target_Next_Date <= outer_test_start).all()
        )
        self.assertTrue((calibration_valid._Source_Position % 5 == 0).all())

    def test_extended_features_do_not_change_when_future_prices_change(self):
        close = pd.Series(100 + np.arange(260) * 0.2)
        market = pd.Series(200 + np.arange(260) * 0.1)

        def make_frame(close_values, market_values):
            return pd.DataFrame({
                "Close": close_values,
                "Return_1d": close_values.pct_change(),
                "Return_5d": close_values.pct_change(5),
                "Vol_20d": close_values.pct_change().rolling(20).std(),
                "Market_Return_1d": market_values.pct_change(),
                "Market_Return_5d": market_values.pct_change(5),
                "Benchmark_Close": market_values,
            })

        future_start = 220
        changed_close = close.copy()
        changed_market = market.copy()
        changed_close.iloc[future_start:] *= 1.5
        changed_market.iloc[future_start:] *= 0.8
        original_features = add_extended_direction_features(
            make_frame(close, market)
        )
        changed_features = add_extended_direction_features(
            make_frame(changed_close, changed_market)
        )
        for feature in EXTENDED_FEATURES:
            self.assertAlmostEqual(
                original_features.loc[future_start - 1, feature],
                changed_features.loc[future_start - 1, feature],
            )

    def test_every_ticker_is_held_out_once(self):
        tickers = [f"T{i}" for i in range(11)]
        folds = make_ticker_folds(tickers, n_folds=5)
        heldout = [ticker for fold in folds for ticker in fold]
        self.assertCountEqual(heldout, tickers)
        self.assertEqual(len(heldout), len(set(heldout)))

    def test_related_share_classes_stay_in_the_same_heldout_fold(self):
        tickers = [f"T{i}" for i in range(12)] + ["GOOG", "GOOGL"]
        folds = make_ticker_folds(tickers, n_folds=5)
        fold_by_ticker = {
            ticker: fold_number
            for fold_number, fold in enumerate(folds)
            for ticker in fold
        }
        self.assertEqual(fold_by_ticker["GOOG"], fold_by_ticker["GOOGL"])

    def test_panel_split_excludes_heldout_tickers_and_unresolved_labels(self):
        frame = pd.DataFrame({
            "Ticker": ["TRAIN", "TRAIN", "TRAIN", "HELDOUT", "HELDOUT"],
            "Prediction_Date": pd.to_datetime([
                "2025-01-01", "2025-01-02", "2025-01-03",
                "2025-01-02", "2025-01-03",
            ]),
            "Target_Next_Date": pd.to_datetime([
                "2025-01-02", "2025-01-03", "2025-01-05",
                "2025-01-03", "2025-01-05",
            ]),
            "_Source_Position": [0, 1, 2, 0, 1],
        })
        train, test = split_panel_fold(
            frame, ["HELDOUT"], "2025-01-03", "2025-01-04", horizon=1
        )
        self.assertEqual(set(train.Ticker), {"TRAIN"})
        self.assertTrue((train.Target_Next_Date <= pd.Timestamp("2025-01-03")).all())
        self.assertEqual(list(test.Ticker), ["HELDOUT"])
        self.assertEqual(list(test.Prediction_Date), [pd.Timestamp("2025-01-03")])


if __name__ == "__main__":
    unittest.main()
