import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import backfill_news_headlines


class TestMonthlyNewsBackfill(unittest.TestCase):
    def test_month_windows_are_non_overlapping_and_end_exclusive(self):
        self.assertEqual(
            backfill_news_headlines.month_windows("2025-01-15", "2025-03-10"),
            [
                ("2025-01-15", "2025-02-01"),
                ("2025-02-01", "2025-03-01"),
                ("2025-03-01", "2025-03-10"),
            ],
        )

    def test_backfill_stops_at_query_cap_and_archives_without_llm(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            with patch.object(
                backfill_news_headlines, "capture_events",
                return_value=[
                    {"row_type": "headline"},
                    {"row_type": "coverage", "coverage_complete": True},
                ],
            ) as capture:
                summary = backfill_news_headlines.backfill_headlines(
                    ["AAPL"], "2025-01-01", "2025-04-01", output,
                    max_queries=2, pause_seconds=0,
                )

        self.assertEqual(summary["attempted"], 2)
        self.assertEqual(summary["saved_headlines"], 2)
        self.assertEqual(capture.call_count, 2)
        self.assertTrue(capture.call_args.kwargs["headlines_only"])

    def test_completed_month_is_skipped_on_resume(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as temp_dir:
            output = os.path.join(temp_dir, "events.csv")
            pd.DataFrame([{
                "row_type": "coverage", "query_ticker": "AAPL",
                "coverage_start": "2025-01-01", "coverage_end": "2025-02-01",
                "coverage_complete": True,
            }]).to_csv(output, index=False)
            with patch.object(
                backfill_news_headlines, "capture_events",
                return_value=[{"row_type": "coverage", "coverage_complete": True}],
            ) as capture:
                summary = backfill_news_headlines.backfill_headlines(
                    ["AAPL"], "2025-01-01", "2025-03-01", output,
                    max_queries=5, pause_seconds=0,
                )

        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["attempted"], 1)
        self.assertEqual(capture.call_args.kwargs["date_from"], "2025-02-01")


if __name__ == "__main__":
    unittest.main()
