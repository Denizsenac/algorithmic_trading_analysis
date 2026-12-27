"""Focused regression tests for target construction and event archive safety."""

import os
import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import capture_news_events
import llm_event_analyzer
from news_fetcher import NewsFetcher
from news_event_features import attach_event_features
from predictor import PricePredictor


class FakeNewsFetcher:
    articles = pd.DataFrame()
    status = "ok"
    source = "test-feed"
    fetch_calls = []
    historical_calls = []

    def __init__(self, ticker):
        self.ticker = ticker
        self.fetch_calls.append(ticker)
        self.last_fetch_status = self.status
        self.last_source = self.source

    def fetch_news(self):
        return self.articles.copy()

    def fetch_google_news_rss(self, date_from=None, date_to=None):
        self.historical_calls.append((self.ticker, date_from, date_to))
        return self.articles.copy()


class TestReturnTargets(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2024-01-01", periods=120)
        stock_returns = np.resize(np.array([0.01, -0.02, 0.005, 0.0]), len(self.index))
        benchmark_returns = np.resize(np.array([0.002, 0.004, -0.003, 0.001]), len(self.index))
        self.prices = pd.DataFrame(
            {
                "Close": 100 * np.cumprod(1 + stock_returns),
                "Benchmark_Close": 200 * np.cumprod(1 + benchmark_returns),
                "Volume": np.arange(len(self.index)) + 1000,
            },
            index=self.index,
        )

    def test_one_session_absolute_target(self):
        predictor = PricePredictor(self.prices, model_type="ridge")
        predictor._prepare_features()
        expected = self.prices.Close.shift(-1) / self.prices.Close - 1
        np.testing.assert_allclose(
            predictor.df.Target_Next_Return.iloc[:-1], expected.iloc[:-1]
        )
        self.assertTrue(pd.isna(predictor.df.Target_Next_Return.iloc[-1]))

    def test_five_session_absolute_target_and_date(self):
        predictor = PricePredictor(self.prices, model_type="ridge", horizon=5)
        predictor._prepare_features()
        expected = self.prices.Close.shift(-5) / self.prices.Close - 1
        np.testing.assert_allclose(
            predictor.df.Target_Next_Return.iloc[:-5], expected.iloc[:-5]
        )
        self.assertEqual(predictor.df.Target_Next_Date.iloc[0], self.index[5])

    def test_excess_target_subtracts_market_return(self):
        predictor = PricePredictor(
            self.prices, model_type="ridge", horizon=5, target_mode="excess"
        )
        predictor._prepare_features()
        expected = (
            self.prices.Close.shift(-5) / self.prices.Close - 1
            - (self.prices.Benchmark_Close.shift(-5) / self.prices.Benchmark_Close - 1)
        )
        np.testing.assert_allclose(
            predictor.df.Target_Next_Return.iloc[:-5], expected.iloc[:-5]
        )

    def test_excess_target_requires_benchmark(self):
        predictor = PricePredictor(
            self.prices.drop(columns="Benchmark_Close"), target_mode="excess"
        )
        with self.assertRaisesRegex(ValueError, "Benchmark_Close"):
            predictor._prepare_features()

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            PricePredictor(self.prices, horizon=3)

    def test_walk_forward_purges_labels_past_validation_cutoff(self):
        predictor = PricePredictor(self.prices, model_type="ridge", horizon=5)
        predictor._prepare_features()
        data = predictor.df.dropna(subset=["Target_Next_Return"] + predictor.features)
        fitted_indexes = []

        class SpyModel:
            def fit(self, x, y):
                fitted_indexes.append(x.index.copy())
                return self

            def predict(self, x):
                return np.zeros(len(x))

        with patch.object(predictor, "_new_model", side_effect=lambda *a, **k: SpyModel()):
            predictor._walk_forward_validate(data, use_xgb=False)
        self.assertGreaterEqual(len(fitted_indexes), 2)
        validation_by_fold = {}
        for row in predictor.validation_predictions:
            validation_by_fold.setdefault(row["Fold"], []).append(row["Prediction_Date"])
        for (fold_number, fitted_index) in enumerate(fitted_indexes, start=1):
            first_test_date = min(validation_by_fold[fold_number])
            last_label_end = predictor.df.loc[fitted_index, "Target_Next_Date"].max()
            self.assertLessEqual(last_label_end, first_test_date)

    def test_five_session_validation_targets_do_not_overlap(self):
        predictor = PricePredictor(self.prices, model_type="ridge", horizon=5)
        predictor._prepare_features()
        data = predictor.df.dropna(subset=["Target_Next_Return"] + predictor.features)
        with patch.object(predictor, "_new_model", side_effect=lambda *a, **k: _ZeroModel()):
            predictor._walk_forward_validate(data, use_xgb=False)
        positions = [self.index.get_loc(row["Prediction_Date"]) for row in predictor.validation_predictions]
        self.assertTrue(all(b - a >= 5 for a, b in zip(positions, positions[1:])))


class _ZeroModel:
    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x))


class TestEventFeatures(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2026-01-01", periods=12)
        self.prices = pd.DataFrame({"Close": np.arange(12) + 100}, index=self.index)

    def test_event_is_lagged_one_session(self):
        events = pd.DataFrame([{
            "row_type": "event", "available_at": "2026-01-05T15:00:00Z",
            "impact_scope": "global", "event_type": "central bank surprise",
            "direction": "negative", "severity": 5,
            "classification_confidence": 0.9,
        }])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        self.assertEqual(featured.loc["2026-01-05", "Event_Global_Count"], 0)
        self.assertEqual(featured.loc["2026-01-06", "Event_Global_Count"], 1)
        self.assertLess(featured.loc["2026-01-06", "Event_Global_Signed"], 0)

    def test_future_available_event_is_not_used_early(self):
        events = pd.DataFrame([{
            "row_type": "event", "available_at": "2026-02-01T15:00:00Z",
            "impact_scope": "global", "event_type": "future event", "severity": 5,
            "classification_confidence": 1, "direction": "positive",
        }])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        self.assertEqual(featured.filter(like="Event_").to_numpy().sum(), 0)

    def test_unclassified_headline_rows_do_not_become_event_features(self):
        events = pd.DataFrame([{
            "row_type": "headline", "event_group_id": "raw-headline",
            "available_at": "2024-01-02T12:00:00Z", "event_detected": True,
            "impact_scope": "issuer", "query_ticker": "AAPL",
            "event_type": "earnings warning", "severity": 5,
            "classification_confidence": 1, "direction": "negative",
        }])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        self.assertEqual(featured.filter(like="Event_").to_numpy().sum(), 0)

    def test_issuer_event_does_not_leak_to_unaffected_ticker(self):
        events = pd.DataFrame([{
            "row_type": "event", "available_at": "2026-01-05T12:00:00Z",
            "impact_scope": "issuer", "query_ticker": "AAPL",
            "event_type": "earnings warning", "severity": 4,
            "classification_confidence": 1, "direction": "negative",
        }])
        aapl = attach_event_features(self.prices, events, "AAPL", "us")
        msft = attach_event_features(self.prices, events, "MSFT", "us")
        self.assertGreater(aapl.Event_Issuer_Count.sum(), 0)
        self.assertEqual(msft.Event_Issuer_Count.sum(), 0)

    def test_sector_event_requires_matching_sector_map(self):
        events = pd.DataFrame([{
            "row_type": "event", "available_at": "2026-01-05T12:00:00Z",
            "impact_scope": "sector", "affected_sectors": '["Technology"]',
            "event_type": "chip export restriction", "severity": 4,
            "classification_confidence": 0.9, "direction": "negative",
        }])
        matched = attach_event_features(
            self.prices, events, "NVDA", "us", sector="Technology"
        )
        unmatched = attach_event_features(self.prices, events, "NVDA", "us")
        self.assertGreater(matched.Event_Sector_Count.sum(), 0)
        self.assertEqual(unmatched.Event_Sector_Count.sum(), 0)

    def test_incomplete_feed_does_not_mark_observed_coverage(self):
        events = pd.DataFrame([{
            "row_type": "coverage", "available_at": "2026-01-05T12:00:00Z",
            "query_ticker": "AAPL", "coverage_complete": False,
        }])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        self.assertEqual(featured.News_Feed_Available.sum(), 0)

    def test_complete_feed_marks_only_queried_ticker(self):
        events = pd.DataFrame([{
            "row_type": "coverage", "available_at": "2026-01-05T12:00:00Z",
            "query_ticker": "AAPL", "coverage_complete": True,
        }])
        aapl = attach_event_features(self.prices, events, "AAPL", "us")
        msft = attach_event_features(self.prices, events, "MSFT", "us")
        self.assertEqual(aapl.News_Feed_Available.sum(), 1)
        self.assertEqual(msft.News_Feed_Available.sum(), 0)

    def test_uncapped_historical_coverage_marks_the_requested_date_range(self):
        events = pd.DataFrame([{
            "row_type": "coverage", "query_ticker": "AAPL",
            "coverage_complete": True, "coverage_start": "2026-01-05",
            "coverage_end": "2026-01-09", "result_limit_reached": False,
        }])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        expected = self.index[
            (self.index >= pd.Timestamp("2026-01-05"))
            & (self.index < pd.Timestamp("2026-01-09"))
        ]
        self.assertEqual(featured.News_Feed_Available.sum(), len(expected))
        self.assertTrue(featured.loc[expected, "News_Feed_Available"].eq(1).all())

    def test_capped_historical_coverage_marks_only_observed_headline_sessions(self):
        events = pd.DataFrame([
            {
                "row_type": "coverage", "event_group_id": "coverage-1",
                "query_ticker": "AAPL", "coverage_complete": True,
                "coverage_start": "2026-01-01", "coverage_end": "2026-02-01",
                "result_limit_reached": True,
            },
            {
                "row_type": "headline", "event_group_id": "headline-1",
                "query_ticker": "AAPL", "available_at": "2026-01-05T12:00:00Z",
            },
        ])
        featured = attach_event_features(self.prices, events, "AAPL", "us")
        self.assertEqual(featured.News_Feed_Available.sum(), 1)
        self.assertEqual(featured.loc["2026-01-06", "News_Feed_Available"], 1)


class TestNewsCapture(unittest.TestCase):
    @staticmethod
    def _articles(*titles):
        return pd.DataFrame([
            {"Title": title, "Date": "2026-01-05T12:00:00Z",
             "Link": f"https://example.test/{i}", "Publisher": "test"}
            for i, title in enumerate(titles)
        ])

    @staticmethod
    def _analysis(title):
        return {
            "event_detected": True, "event_type": "earnings announcement",
            "category": "company", "impact_scope": "issuer",
            "named_entities": ["Example Co"], "affected_tickers": ["AAPL"],
            "affected_sectors": [], "countries": ["US"], "direction": "positive",
            "severity": 3, "classification_confidence": 0.8,
        }

    def test_capture_writes_timestamps_and_coverage(self):
        FakeNewsFetcher.articles = self._articles("Headline A")
        FakeNewsFetcher.fetch_calls = []
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event", self._analysis), \
                 patch.object(capture_news_events.time, "sleep"):
                records = capture_news_events.capture_events(["AAPL"], 1, output)
            saved = pd.read_csv(output)
        event = saved.loc[saved.row_type == "event"].iloc[0]
        coverage = saved.loc[saved.row_type == "coverage"].iloc[0]
        headline = saved.loc[saved.row_type == "headline"].iloc[0]
        self.assertTrue(pd.notna(pd.to_datetime(event.available_at, utc=True)))
        self.assertGreaterEqual(
            pd.to_datetime(event.available_at, utc=True),
            pd.to_datetime(event.first_seen_at, utc=True),
        )
        self.assertTrue(bool(coverage.coverage_complete))
        self.assertEqual(int(coverage.result_count), 1)
        self.assertTrue(pd.isna(coverage.coverage_start))
        self.assertEqual(event.availability_basis, "observed_live_after_analysis")
        self.assertEqual(headline.classification_status, "classified")
        self.assertEqual(len(records), 3)

    def test_headlines_only_archives_without_calling_gemini(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B")
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event") as analyze:
                capture_news_events.capture_events(
                    ["AAPL"], 1, output,
                    date_from="2026-01-01", date_to="2026-02-01",
                    headlines_only=True, max_headlines=10,
                )
            saved = pd.read_csv(output)

        self.assertEqual(analyze.call_count, 0)
        self.assertEqual((saved.row_type == "headline").sum(), 2)
        self.assertEqual((saved.row_type == "event").sum(), 0)
        self.assertTrue((
            saved.loc[saved.row_type == "headline", "classification_status"] == "pending"
        ).all())

    def test_pending_headlines_can_be_classified_without_refetching(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B")
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(
                     capture_news_events, "analyze_news_event",
                 ) as single_analyze, \
                 patch.object(
                     capture_news_events, "analyze_news_events_batch",
                     return_value=[self._analysis("Headline A")],
                 ) as batch_analyze, \
                 patch.object(capture_news_events.time, "sleep"):
                capture_news_events.capture_events(
                    ["AAPL"], 1, output,
                    date_from="2026-01-01", date_to="2026-02-01",
                    headlines_only=True, max_headlines=10,
                )
                single_analyze.assert_not_called()
                count = capture_news_events.classify_pending_headlines(
                    output, max_new=1
                )
            saved = pd.read_csv(output)

        self.assertEqual(count, 1)
        batch_analyze.assert_called_once_with(["Headline A"])
        self.assertEqual((saved.row_type == "event").sum(), 1)
        self.assertEqual((saved.row_type == "headline").sum(), 2)
        self.assertEqual(
            (saved.loc[saved.row_type == "headline", "classification_status"] == "classified").sum(),
            1,
        )
        event = saved.loc[saved.row_type == "event"].iloc[0]
        self.assertEqual(event.availability_basis, "historical_publication_time_assumed")
        self.assertEqual(
            pd.to_datetime(event.available_at, utc=True),
            pd.to_datetime(event.public_at, utc=True),
        )

    def test_failed_batch_is_persisted_and_can_be_resumed(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B")
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event"), \
                 patch.object(capture_news_events.time, "sleep"):
                capture_news_events.capture_events(
                    ["AAPL"], 1, output,
                    date_from="2026-01-01", date_to="2026-02-01",
                    headlines_only=True, max_headlines=10,
                )
            with patch.object(
                capture_news_events, "analyze_news_events_batch",
                side_effect=RuntimeError("temporary service issue"),
            ):
                failed_count = capture_news_events.classify_pending_headlines(
                    output, max_new=2, batch_size=2, pause_seconds=0
                )
            failed = pd.read_csv(output)
            self.assertEqual(failed_count, 0)
            self.assertTrue((
                failed.loc[failed.row_type == "headline", "classification_status"]
                == "failed"
            ).all())
            with patch.object(
                capture_news_events, "analyze_news_events_batch",
                return_value=[self._analysis("A"), self._analysis("B")],
            ):
                resumed_count = capture_news_events.classify_pending_headlines(
                    output, max_new=2, batch_size=2, pause_seconds=0
                )
            resumed = pd.read_csv(output)
        self.assertEqual(resumed_count, 2)
        self.assertEqual((resumed.row_type == "event").sum(), 2)
        self.assertTrue((
            resumed.loc[resumed.row_type == "headline", "classification_status"]
            == "classified"
        ).all())

    def test_gemini_error_keeps_partial_archive_and_incomplete_coverage(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B")
        def fail_second(title):
            if title == "Headline B":
                raise RuntimeError("quota exhausted")
            return self._analysis(title)
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event", fail_second), \
                 patch.object(capture_news_events.time, "sleep"):
                capture_news_events.capture_events(["AAPL"], 5, output)
            saved = pd.read_csv(output)
        self.assertEqual((saved.row_type == "event").sum(), 1)
        coverage = saved.loc[saved.row_type == "coverage"].iloc[0]
        failed_headline = saved.loc[
            (saved.row_type == "headline")
            & (saved.classification_status == "failed")
        ].iloc[0]
        self.assertFalse(bool(coverage.coverage_complete))
        self.assertEqual(failed_headline.title, "Headline B")

    def test_max_new_caps_api_calls(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B", "Headline C")
        FakeNewsFetcher.fetch_calls = []
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event", side_effect=self._analysis) as analyze, \
                 patch.object(capture_news_events.time, "sleep"):
                capture_news_events.capture_events(["AAPL", "NVDA"], 1, output)
            self.assertEqual(analyze.call_count, 1)
            self.assertEqual(FakeNewsFetcher.fetch_calls, ["AAPL"])

    def test_historical_rss_uses_publication_time_as_explicit_assumption(self):
        FakeNewsFetcher.articles = self._articles("Historical headline")
        FakeNewsFetcher.historical_calls = []
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher), \
                 patch.object(capture_news_events, "analyze_news_event", self._analysis), \
                 patch.object(capture_news_events.time, "sleep"):
                capture_news_events.capture_events(
                    ["AAPL"], 1, output,
                    date_from="2026-01-01", date_to="2026-02-01",
                )
            saved = pd.read_csv(output)
        event = saved.loc[saved.row_type == "event"].iloc[0]
        coverage = saved.loc[saved.row_type == "coverage"].iloc[0]
        self.assertEqual(
            FakeNewsFetcher.historical_calls,
            [("AAPL", "2026-01-01", "2026-02-01")],
        )
        self.assertEqual(coverage.coverage_start, "2026-01-01")
        self.assertEqual(coverage.coverage_end, "2026-02-01")
        self.assertEqual(
            pd.to_datetime(event.available_at, utc=True),
            pd.to_datetime(event.public_at, utc=True),
        )
        self.assertEqual(
            event.availability_basis, "historical_publication_time_assumed"
        )

    def test_same_historical_window_does_not_duplicate_headlines_or_coverage(self):
        FakeNewsFetcher.articles = self._articles("Headline A", "Headline B")
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FakeNewsFetcher):
                for _ in range(2):
                    capture_news_events.capture_events(
                        ["AAPL"], 1, output,
                        date_from="2026-01-01", date_to="2026-02-01",
                        headlines_only=True, max_headlines=10,
                    )
            saved = pd.read_csv(output)

        self.assertEqual((saved.row_type == "headline").sum(), 2)
        self.assertEqual((saved.row_type == "coverage").sum(), 1)

    def test_completed_ticker_is_checkpointed_if_next_fetch_raises(self):
        FakeNewsFetcher.articles = self._articles("Headline A")

        class FailsOnSecondTicker(FakeNewsFetcher):
            def fetch_news(self):
                if self.ticker == "NVDA":
                    raise RuntimeError("feed fetch failed")
                return self.articles.copy()

        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", FailsOnSecondTicker), \
                 patch.object(capture_news_events, "analyze_news_event", self._analysis), \
                 patch.object(capture_news_events.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "feed fetch failed"):
                    capture_news_events.capture_events(["AAPL", "NVDA"], 5, output)
            saved = pd.read_csv(output)
        self.assertEqual((saved.row_type == "event").sum(), 1)
        self.assertEqual(
            set(saved.loc[saved.row_type == "coverage", "query_ticker"]),
            {"AAPL"},
        )

    def test_all_news_sources_unavailable_returns_clear_failure(self):
        class UnavailableFetcher(FakeNewsFetcher):
            status = "unavailable"

        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(capture_news_events, "NewsFetcher", UnavailableFetcher):
                with self.assertRaisesRegex(RuntimeError, "Hiçbir haber kaynağına erişilemedi"):
                    capture_news_events.capture_events(["AAPL"], 1, output)
            self.assertFalse(os.path.exists(output))


class TestGoogleNewsRss(unittest.TestCase):
    def test_historical_query_uses_date_filters_and_bounded_request(self):
        class Response:
            content = (
                b"<rss><channel><item><title>Headline</title>"
                b"<link>https://example.test/story</link>"
                b"<pubDate>Wed, 15 Jan 2025 09:00:00 GMT</pubDate>"
                b"<source>Example</source></item></channel></rss>"
            )

            @staticmethod
            def raise_for_status():
                return None

        with patch("news_fetcher.ensure_ssl_certs"), \
             patch("news_fetcher.requests.get", return_value=Response()) as get:
            fetcher = NewsFetcher("AAPL")
            articles = fetcher.fetch_google_news_rss(
                "2025-01-01", "2025-02-01"
            )

        params = get.call_args.kwargs["params"]
        self.assertIn("after:2025-01-01", params["q"])
        self.assertIn("before:2025-02-01", params["q"])
        self.assertEqual(get.call_args.kwargs["timeout"], 10)
        self.assertEqual(len(articles), 1)
        self.assertEqual(fetcher.last_fetch_status, "ok")

    def test_empty_successful_feed_is_recorded_as_covered(self):
        class Response:
            content = b"<rss><channel></channel></rss>"

            @staticmethod
            def raise_for_status():
                return None

        with patch("news_fetcher.ensure_ssl_certs"), \
             patch("news_fetcher.requests.get", return_value=Response()):
            fetcher = NewsFetcher("AAPL")
            articles = fetcher.fetch_google_news_rss()

        self.assertTrue(articles.empty)
        self.assertEqual(fetcher.last_fetch_status, "ok")
        self.assertEqual(fetcher.last_source, "google_news_rss")


class TestLlmRequestTimeout(unittest.TestCase):
    def test_gemini_client_uses_configured_timeout(self):
        client = Mock()
        client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps({
                "category": "other",
                "direction": "unclear",
                "impact_scope": "unclear",
                "event_type": "other",
            })
        )
        with patch.dict(os.environ, {
            "GEMINI_API_KEY": "test-key",
            "LLM_REQUEST_TIMEOUT_MS": "12345",
        }), patch.object(llm_event_analyzer.genai, "Client", return_value=client) as create_client:
            llm_event_analyzer.analyze_news_event("A company published a headline.")

        http_options = create_client.call_args.kwargs["http_options"]
        self.assertEqual(http_options.timeout, 12345)

    def test_batch_analyzer_returns_results_in_input_order(self):
        result = {
            "event_detected": True, "summary": "Company event",
            "event_type": "earnings", "category": "other",
            "impact_scope": "issuer", "countries": [], "named_entities": [],
            "affected_tickers": [], "affected_sectors": [], "direction": "unclear",
            "potential_channels": [], "severity": 2, "severity_rationale": "",
            "classification_confidence": 0.8, "evidence": ["earnings"], "unknowns": [],
        }
        client = Mock()
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps({
            "results": [
                {"index": 1, **result, "event_type": "second"},
                {"index": 0, **result, "event_type": "first"},
            ]
        }))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_event_analyzer.genai, "Client", return_value=client):
            analyses = llm_event_analyzer.analyze_news_events_batch(["One", "Two"])
        self.assertEqual([item["event_type"] for item in analyses], ["first", "second"])


if __name__ == "__main__":
    unittest.main()
