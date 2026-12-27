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
    run_cached_benchmark,
    select_past_probability_threshold,
    summarize_direction_predictions,
    walk_forward_direction,
)
from benchmark_direction_panel import (
    BASE_FEATURES,
    EXTENDED_FEATURES,
    BIST_BANK_PEER_FEATURES,
    CROSS_SECTIONAL_BREADTH_FEATURES,
    add_bist_bank_peer_features,
    add_cross_sectional_breadth_features,
    add_extended_direction_features,
    decision_threshold_type,
    filter_market_panel,
    make_ticker_folds,
    per_ticker_history_training,
    restrict_training_window,
    regression_return_to_direction,
    run_unseen_ticker_benchmark,
    select_training_thresholds,
    select_past_only_recency_window,
    rolling_calibration_folds,
    split_recency_validation_fold,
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

    def test_price_and_event_arms_use_identical_prediction_dates(self):
        data = self.data.copy()
        data["Event_Global_Count"] = (np.arange(len(data)) % 9 == 0).astype(float)
        data["News_Feed_Available"] = 1.0
        with patch(
            "benchmark_direction.build_classifiers",
            return_value={"fake": FakeDirectionalModel()},
        ):
            price_rows = walk_forward_direction(
                data, "TEST", 1, initial_train_sessions=80,
                sample_mask_column="News_Feed_Available", feature_set="price_only",
                model_names=["fake"],
            )
            event_rows = walk_forward_direction(
                data, "TEST", 1, initial_train_sessions=80,
                extra_features=["Event_Global_Count"],
                sample_mask_column="News_Feed_Available",
                feature_set="price_plus_events",
                model_names=["fake"],
            )
        price_dates = [row["Prediction_Date"] for row in price_rows]
        event_dates = [row["Prediction_Date"] for row in event_rows]
        self.assertEqual(price_dates, event_dates)
        self.assertTrue(all(row["Feature_Set"] == "price_only" for row in price_rows))
        self.assertTrue(all(
            row["Feature_Set"] == "price_plus_events" for row in event_rows
        ))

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
    def test_cache_only_benchmark_reads_all_required_prices_without_network(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for ticker in ("XU100.IS", "SPY", "TEST"):
                pd.DataFrame(
                    {"Close": [100.0, 101.0], "Volume": [1000, 1100]},
                    index=pd.DatetimeIndex(["2021-01-01", "2021-01-04"], name="Date"),
                ).to_csv(Path(temp_dir) / f"{ticker}.csv")
            expected = pd.DataFrame([{"ok": True}])
            with patch(
                "benchmark_direction._evaluate_benchmark", return_value=expected
            ) as evaluate:
                actual = run_cached_benchmark(["TEST"], [1], price_cache_dir=temp_dir)

        self.assertTrue(actual.equals(expected))
        prices = evaluate.call_args.args[3]
        self.assertEqual(set(prices), {"XU100.IS", "SPY", "TEST"})
        self.assertEqual(str(prices["TEST"].index.tz), "America/New_York")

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
    def test_rolling_calibration_folds_use_only_resolved_past_rows(self):
        dates = pd.bdate_range("2020-01-01", periods=1000)
        frame = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": np.arange(len(dates) - 1) % 2,
        })
        outer_test_start = dates[-1]

        folds = rolling_calibration_folds(
            frame, outer_test_start, horizon=1, n_folds=3
        )

        self.assertEqual(len(folds), 3)
        previous_end = None
        for start, end, calibration_train, calibration_valid in folds:
            self.assertLess(calibration_train.Prediction_Date.max(), start)
            self.assertLessEqual(calibration_train.Target_Next_Date.max(), start)
            self.assertGreaterEqual(calibration_valid.Prediction_Date.min(), start)
            self.assertLess(calibration_valid.Prediction_Date.max(), end)
            self.assertLessEqual(calibration_valid.Target_Next_Date.max(), end)
            self.assertLessEqual(end, outer_test_start)
            if previous_end is not None:
                self.assertEqual(start, previous_end)
            previous_end = end

    def test_threshold_aggregates_multiple_rolling_validation_windows(self):
        dates = pd.bdate_range("2020-01-01", periods=1000)
        frame = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": np.arange(len(dates) - 1) % 2,
            "Feature": np.arange(len(dates) - 1, dtype=float),
        }, index=dates[:-1])

        class RecordingProbabilityModel:
            fit_end_dates = []
            validation_start_dates = []

            def fit(self, x, y):
                self.fit_end_dates.append(x.index.max())
                return self

            def predict_proba(self, x):
                self.validation_start_dates.append(x.index.min())
                return np.tile([0.49, 0.51], (len(x), 1))

        RecordingProbabilityModel.fit_end_dates = []
        RecordingProbabilityModel.validation_start_dates = []
        model = RecordingProbabilityModel()
        with patch(
            "benchmark_direction_panel.build_classifiers",
            return_value={"fake": model},
        ) as builder:
            decision_threshold, confidence_thresholds = select_training_thresholds(
                frame, ["Feature"], "fake", dates[-1], horizon=1,
                target_coverages=(0.1,),
            )

        self.assertEqual(builder.call_count, 3)
        self.assertEqual(len(model.fit_end_dates), 3)
        self.assertEqual(len(model.validation_start_dates), 3)
        self.assertTrue(all(
            fit_end < valid_start
            for fit_end, valid_start in zip(
                model.fit_end_dates, model.validation_start_dates
            )
        ))
        self.assertGreaterEqual(decision_threshold, 0.25)
        self.assertLessEqual(decision_threshold, 0.75)
        self.assertIn(0.1, confidence_thresholds)

    def test_rolling_calibration_falls_back_without_enough_history(self):
        dates = pd.bdate_range("2024-01-01", periods=80)
        frame = pd.DataFrame({
            "Prediction_Date": dates[:-1],
            "Target_Next_Date": dates[1:],
            "_Source_Position": np.arange(len(dates) - 1),
            "Target_Up": np.arange(len(dates) - 1) % 2,
            "Feature": np.arange(len(dates) - 1, dtype=float),
        })

        with patch("benchmark_direction_panel.build_classifiers") as builder:
            decision_threshold, confidence_thresholds = select_training_thresholds(
                frame, ["Feature"], "fake", dates[-1], horizon=1,
                target_coverages=(0.1, 0.2),
            )

        self.assertEqual(decision_threshold, 0.5)
        self.assertTrue(np.isinf(confidence_thresholds[0.1]))
        self.assertTrue(np.isinf(confidence_thresholds[0.2]))
        builder.assert_not_called()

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

    def test_cross_sectional_breadth_excludes_target_ticker_and_separates_markets(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime(["2025-01-02"] * 6),
            "Ticker": ["A.IS", "B.IS", "C.IS", "AAPL", "MSFT", "NVDA"],
            "Return_1d": [0.50, -0.20, 0.10, 0.90, -0.01, -0.02],
            "Return_5d": [0.40, -0.10, 0.20, 0.80, -0.03, -0.01],
        })

        features = add_cross_sectional_breadth_features(
            panel, minimum_peers=2
        ).set_index("Ticker")

        self.assertAlmostEqual(features.loc["A.IS", "Peer_Up_Breadth_1d"], 0.5)
        self.assertAlmostEqual(features.loc["A.IS", "Peer_Median_Return_1d"], -0.05)
        self.assertAlmostEqual(features.loc["A.IS", "Peer_Return_IQR_1d"], 0.15)
        self.assertAlmostEqual(features.loc["B.IS", "Peer_Up_Breadth_1d"], 1.0)
        self.assertAlmostEqual(features.loc["AAPL", "Peer_Up_Breadth_1d"], 0.0)
        self.assertAlmostEqual(features.loc["AAPL", "Peer_Median_Return_1d"], -0.015)
        self.assertEqual(len(CROSS_SECTIONAL_BREADTH_FEATURES), 6)

    def test_cross_sectional_breadth_does_not_use_future_dates(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime([
                "2025-01-02", "2025-01-02", "2025-01-02",
                "2025-01-03", "2025-01-03", "2025-01-03",
            ]),
            "Ticker": ["A.IS", "B.IS", "C.IS"] * 2,
            "Return_1d": [0.02, -0.01, 0.03, 0.04, 0.05, 0.06],
            "Return_5d": [0.10, -0.02, 0.20, 0.40, 0.50, 0.60],
        })
        future_changed = panel.copy()
        future_mask = future_changed["Prediction_Date"] > pd.Timestamp("2025-01-02")
        future_changed.loc[future_mask, ["Return_1d", "Return_5d"]] = -10.0

        original = add_cross_sectional_breadth_features(panel, minimum_peers=2)
        changed = add_cross_sectional_breadth_features(
            future_changed, minimum_peers=2
        )
        first_day = original["Prediction_Date"] == pd.Timestamp("2025-01-02")
        for feature in CROSS_SECTIONAL_BREADTH_FEATURES:
            np.testing.assert_allclose(
                original.loc[first_day, feature].to_numpy(),
                changed.loc[first_day, feature].to_numpy(),
            )

    def test_cross_sectional_breadth_uses_neutral_fallback_with_too_few_peers(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime(["2025-01-02", "2025-01-02"]),
            "Ticker": ["A.IS", "B.IS"],
            "Return_1d": [0.04, -0.02],
            "Return_5d": [0.10, -0.03],
        })

        features = add_cross_sectional_breadth_features(panel)
        self.assertFalse(features[list(CROSS_SECTIONAL_BREADTH_FEATURES)].isna().any().any())
        self.assertTrue((features[list(CROSS_SECTIONAL_BREADTH_FEATURES)] == 0.0).all().all())

    def test_bank_peer_returns_exclude_the_current_bank_ticker(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime(["2025-01-02"] * 4),
            "Ticker": ["BANK_A", "BANK_B", "BANK_C", "OTHER"],
            "Return_1d": [0.30, 0.10, -0.10, 0.02],
            "Return_5d": [0.50, 0.20, 0.00, 0.03],
            "Return_20d": [0.70, 0.30, 0.10, 0.04],
        })

        features = add_bist_bank_peer_features(
            panel, bank_tickers={"BANK_A", "BANK_B", "BANK_C"}
        ).set_index("Ticker")

        self.assertAlmostEqual(features.loc["BANK_A", "BIST_Bank_Peer_Return_1d"], 0.0)
        self.assertAlmostEqual(features.loc["BANK_A", "BIST_Bank_Relative_Return_1d"], 0.30)
        self.assertAlmostEqual(features.loc["BANK_B", "BIST_Bank_Peer_Return_5d"], 0.25)
        self.assertAlmostEqual(features.loc["OTHER", "BIST_Bank_Peer_Return_20d"], (0.70 + 0.30 + 0.10) / 3)
        self.assertEqual(len(BIST_BANK_PEER_FEATURES), 6)

    def test_bank_peer_features_do_not_use_future_dates(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime([
                "2025-01-02", "2025-01-02", "2025-01-02",
                "2025-01-03", "2025-01-03", "2025-01-03",
            ]),
            "Ticker": ["BANK_A", "BANK_B", "OTHER"] * 2,
            "Return_1d": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            "Return_5d": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60],
            "Return_20d": [0.11, 0.21, 0.31, 0.41, 0.51, 0.61],
        })
        future_changed = panel.copy()
        future_mask = future_changed["Prediction_Date"] > pd.Timestamp("2025-01-02")
        future_changed.loc[future_mask, ["Return_1d", "Return_5d", "Return_20d"]] = 10.0

        original = add_bist_bank_peer_features(
            panel, bank_tickers={"BANK_A", "BANK_B"}
        )
        changed = add_bist_bank_peer_features(
            future_changed, bank_tickers={"BANK_A", "BANK_B"}
        )
        first_day = original["Prediction_Date"] == pd.Timestamp("2025-01-02")
        for feature in BIST_BANK_PEER_FEATURES:
            np.testing.assert_allclose(
                original.loc[first_day, feature].to_numpy(),
                changed.loc[first_day, feature].to_numpy(),
            )

    def test_bank_peer_features_use_neutral_fallback_with_too_few_peers(self):
        panel = pd.DataFrame({
            "Prediction_Date": pd.to_datetime(["2025-01-02", "2025-01-02"]),
            "Ticker": ["BANK_A", "OTHER"],
            "Return_1d": [0.04, 0.02],
            "Return_5d": [0.10, 0.03],
            "Return_20d": [0.20, 0.05],
        })

        features = add_bist_bank_peer_features(panel, bank_tickers={"BANK_A"})
        self.assertFalse(features[list(BIST_BANK_PEER_FEATURES)].isna().any().any())
        self.assertEqual(features.loc[0, "BIST_Bank_Peer_Return_1d"], 0.0)
        self.assertAlmostEqual(features.loc[0, "BIST_Bank_Relative_Return_1d"], 0.04)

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

    def test_training_windows_use_distinct_past_sessions_with_resolved_labels(self):
        dates = pd.bdate_range("2023-01-02", periods=700)
        frame = pd.DataFrame([
            {
                "Ticker": ticker,
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 5],
                "Target_Up": position % 2,
            }
            for ticker in ("A", "B", "C")
            for position in range(len(dates) - 5)
        ])
        outer_test_start = dates[650]

        expanding = restrict_training_window(frame, outer_test_start)
        trailing_252 = restrict_training_window(frame, outer_test_start, 252)
        trailing_504 = restrict_training_window(frame, outer_test_start, 504)

        self.assertEqual(expanding["Prediction_Date"].nunique(), 646)
        for windowed, expected_sessions in (
            (trailing_252, 252),
            (trailing_504, 504),
        ):
            self.assertEqual(
                windowed["Prediction_Date"].nunique(), expected_sessions
            )
            self.assertTrue(
                (windowed["Prediction_Date"] < outer_test_start).all()
            )
            self.assertTrue(
                (windowed["Target_Next_Date"] <= outer_test_start).all()
            )
            self.assertEqual(windowed["Target_Next_Date"].max(), outer_test_start)
            self.assertEqual(len(windowed), expected_sessions * 3)

    def test_training_windows_count_sessions_per_ticker_calendar(self):
        dates = pd.bdate_range("2025-01-02", periods=12)
        rows = []
        for position in range(9):
            rows.append({
                "Ticker": "A",
                "Prediction_Date": dates[position],
                "Target_Next_Date": (
                    dates[11] if position == 8 else dates[position + 1]
                ),
                "Target_Up": position % 2,
            })
        for position in range(2, 10):
            rows.append({
                "Ticker": "B",
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 1],
                "Target_Up": position % 2,
            })
        frame = pd.DataFrame(rows)
        outer_test_start = dates[10]

        windowed = restrict_training_window(frame, outer_test_start, 3)

        self.assertEqual(windowed.groupby("Ticker")["Prediction_Date"].nunique().to_dict(), {
            "A": 3,
            "B": 3,
        })
        self.assertEqual(
            set(windowed.loc[windowed["Ticker"] == "A", "Prediction_Date"]),
            set(dates[5:8]),
        )
        self.assertEqual(
            set(windowed.loc[windowed["Ticker"] == "B", "Prediction_Date"]),
            set(dates[7:10]),
        )
        self.assertTrue((windowed["Prediction_Date"] < outer_test_start).all())
        self.assertTrue((windowed["Target_Next_Date"] <= outer_test_start).all())

    def test_recency_validation_is_nested_inside_outer_training_boundary(self):
        dates = pd.bdate_range("2023-01-02", periods=700)
        train = pd.DataFrame([
            {
                "Ticker": ticker,
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 5],
                "_Source_Position": position,
                "Target_Up": position % 2,
                "Feature": float(position),
            }
            for ticker in ("A", "B", "C", "D", "E")
            for position in range(len(dates) - 5)
        ]).set_index("Prediction_Date", drop=False)
        outer_test_start = dates[650]

        validation_start, calibration_train, calibration_valid = (
            split_recency_validation_fold(
                train, outer_test_start, horizon=5
            )
        )

        self.assertIsNotNone(validation_start)
        self.assertLess(calibration_train.Prediction_Date.max(), validation_start)
        self.assertLessEqual(
            calibration_train.Target_Next_Date.max(), validation_start
        )
        self.assertGreaterEqual(
            calibration_valid.Prediction_Date.min(), validation_start
        )
        self.assertLess(calibration_valid.Prediction_Date.max(), outer_test_start)
        self.assertLessEqual(
            calibration_valid.Target_Next_Date.max(), outer_test_start
        )
        self.assertTrue(
            (calibration_valid._Source_Position % 5 == 0).all()
        )

    def test_recency_window_selection_ties_prefer_expanding_history(self):
        dates = pd.bdate_range("2023-01-02", periods=700)
        train = pd.DataFrame([
            {
                "Ticker": ticker,
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 5],
                "_Source_Position": position,
                "Target_Up": position % 2,
                "Feature": float(position),
            }
            for ticker in ("A", "B", "C", "D", "E")
            for position in range(len(dates) - 5)
        ]).set_index("Prediction_Date", drop=False)
        outer_test_start = dates[650]
        fit_date_ranges = []

        class ConstantProbabilityModel:
            def fit(self, features, target):
                fit_date_ranges.append((features.index.min(), features.index.max()))
                return self

            def predict_proba(self, features):
                return np.tile([0.49, 0.51], (len(features), 1))

        model = ConstantProbabilityModel()
        with patch(
            "benchmark_direction_panel.build_classifiers",
            return_value={"xgboost_classifier": model},
        ) as builder:
            selected_window, scores = select_past_only_recency_window(
                train, ["Feature"], outer_test_start, horizon=5
            )

        validation_start, _, _ = split_recency_validation_fold(
            train, outer_test_start, horizon=5
        )
        self.assertIsNone(selected_window)
        self.assertEqual(set(scores), {None, 252, 504})
        self.assertEqual(len(set(scores.values())), 1)
        self.assertEqual(builder.call_count, 3)
        self.assertEqual(len(fit_date_ranges), 3)
        self.assertTrue(all(end < validation_start for _, end in fit_date_ranges))

    def test_per_ticker_history_uses_only_own_resolved_past_rows(self):
        dates = pd.bdate_range("2025-01-02", periods=20)
        panel = pd.DataFrame([
            {
                "Ticker": ticker,
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 5],
                "Target_Up": position % 2,
            }
            for ticker in ("KNOWN", "OTHER")
            for position in range(len(dates) - 5)
        ])
        outer_test_start = dates[15]

        training = per_ticker_history_training(
            panel, "KNOWN", outer_test_start
        )

        self.assertEqual(set(training["Ticker"]), {"KNOWN"})
        self.assertTrue(
            (training["Prediction_Date"] < outer_test_start).all()
        )
        self.assertTrue(
            (training["Target_Next_Date"] <= outer_test_start).all()
        )
        self.assertEqual(training["Target_Next_Date"].max(), outer_test_start)
        self.assertEqual(len(training), 11)

    def test_regression_return_sign_maps_zero_to_down(self):
        directions = regression_return_to_direction([-0.02, 0.0, 0.015])
        np.testing.assert_array_equal(directions, [0, 0, 1])

    def test_decision_threshold_types_identify_each_unit(self):
        self.assertEqual(
            decision_threshold_type(
                "xgboost_regressor_sign_pooled_unseen_ticker", 0.0
            ),
            "return_fraction",
        )
        self.assertEqual(
            decision_threshold_type("xgboost_classifier_pooled_unseen_ticker", 0.5),
            "probability",
        )
        self.assertEqual(
            decision_threshold_type("baseline_always_up", None), "none"
        )

    def test_base_xgb_calibration_is_separate_and_keeps_fixed_predictions(self):
        dates = pd.bdate_range("2024-01-02", periods=130)
        rows = []
        for ticker_index, ticker in enumerate(("A", "B", "C")):
            for position in range(len(dates) - 1):
                row = {
                    "Ticker": ticker,
                    "Prediction_Date": dates[position],
                    "Target_Next_Date": dates[position + 1],
                    "_Source_Position": position,
                    "Target_Up": position % 2,
                    "Target_Next_Return": (position - 60) / 1000.0,
                }
                row.update({
                    feature: (position + ticker_index) / 100.0
                    for feature in BASE_FEATURES
                })
                rows.append(row)
        panel = pd.DataFrame(rows)

        class FixedProbabilityModel:
            def fit(self, features, target):
                return self

            def predict_proba(self, features):
                return np.tile([0.4, 0.6], (len(features), 1))

        with (
            patch(
                "benchmark_direction_panel.build_classifiers",
                side_effect=lambda _target: {
                    "xgboost_classifier": FixedProbabilityModel()
                },
            ),
            patch(
                "benchmark_direction_panel.select_training_thresholds",
                return_value=(0.65, {0.1: 0.08, 0.2: 0.12}),
            ),
            patch("benchmark_direction_panel.XGBRegressor", None),
        ):
            predictions = run_unseen_ticker_benchmark(
                panel,
                horizon=1,
                initial_train_sessions=110,
                ticker_folds=3,
                time_folds=1,
                target_coverages=(0.1, 0.2),
            )

        fixed = predictions[
            predictions["Model"] == "xgboost_classifier_pooled_unseen_ticker"
        ]
        calibrated = predictions[
            predictions["Model"]
            == "xgboost_classifier_calibrated_base_pooled_unseen_ticker"
        ]
        selective_10 = predictions[
            predictions["Model"]
            == "xgboost_classifier_selective_10pct_base_pooled_unseen_ticker"
        ]

        self.assertFalse(fixed.empty)
        self.assertFalse(calibrated.empty)
        self.assertFalse(selective_10.empty)
        self.assertTrue((fixed["Decision_Threshold"] == 0.5).all())
        self.assertTrue((calibrated["Decision_Threshold"] == 0.65).all())
        self.assertTrue(
            (calibrated["Decision_Threshold_Type"] == "probability").all()
        )
        self.assertTrue((fixed["Predicted_Up"] == 1).all())
        self.assertTrue((calibrated["Predicted_Up"] == 0).all())
        self.assertTrue(
            np.allclose(fixed["Probability_Up"], calibrated["Probability_Up"])
        )

    def test_regressor_fold_uses_existing_purged_outer_training_rows(self):
        dates = pd.bdate_range("2025-01-02", periods=25)
        frame = pd.DataFrame([
            {
                "Ticker": ticker,
                "Prediction_Date": dates[position],
                "Target_Next_Date": dates[position + 5],
                "_Source_Position": position,
                "Target_Up": int(position % 2 == 0),
                "Target_Next_Return": (position - 7) / 1000.0,
            }
            for ticker in ("TRAIN", "HELDOUT")
            for position in range(20)
        ])
        outer_test_start = dates[15]
        outer_test_end = dates[20]

        train, test = split_panel_fold(
            frame, ["HELDOUT"], outer_test_start, outer_test_end, horizon=5
        )

        self.assertEqual(set(train["Ticker"]), {"TRAIN"})
        self.assertTrue((train["Prediction_Date"] < outer_test_start).all())
        self.assertTrue(
            (train["Target_Next_Date"] <= outer_test_start).all()
        )
        self.assertEqual(train["Target_Next_Date"].max(), outer_test_start)
        self.assertEqual(set(test["Ticker"]), {"HELDOUT"})
        self.assertTrue((test["_Source_Position"] % 5 == 0).all())
        self.assertEqual(list(test["Prediction_Date"]), [outer_test_start])


if __name__ == "__main__":
    unittest.main()
