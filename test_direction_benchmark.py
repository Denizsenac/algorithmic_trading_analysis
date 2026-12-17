"""Regression tests for the up/down classification experiment."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark_direction import (
    select_past_probability_threshold,
    summarize_direction_predictions,
    walk_forward_direction,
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


if __name__ == "__main__":
    unittest.main()
