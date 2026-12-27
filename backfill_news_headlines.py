"""Resumable monthly backfill of raw market headlines from Google News RSS."""

import argparse
import sys
import time
from datetime import date, timedelta

import pandas as pd

from capture_news_events import capture_events


DEFAULT_TICKERS = ["THYAO.IS", "ASELS.IS", "GARAN.IS", "AAPL", "NVDA", "TSLA"]


def month_windows(date_from, date_to):
    """Return consecutive, non-overlapping monthly date windows [start, end)."""
    start = date.fromisoformat(date_from)
    end = date.fromisoformat(date_to)
    if start >= end:
        raise ValueError("--from-date, --to-date tarihinden önce olmalı")
    windows = []
    cursor = start
    while cursor < end:
        next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        window_end = min(next_month, end)
        windows.append((cursor.isoformat(), window_end.isoformat()))
        cursor = window_end
    return windows


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value) if pd.notna(value) else False


def completed_windows(output):
    """Load successful query windows so an interrupted backfill can resume."""
    try:
        coverage = pd.read_csv(output)
    except FileNotFoundError:
        return set()
    required = {"row_type", "query_ticker", "coverage_start", "coverage_end", "coverage_complete"}
    if not required.issubset(coverage.columns):
        return set()
    coverage = coverage[coverage["row_type"].astype(str).str.lower() == "coverage"]
    return {
        (
            str(row.query_ticker).upper(),
            str(row.coverage_start),
            str(row.coverage_end),
        )
        for row in coverage.itertuples()
        if _as_bool(row.coverage_complete)
        and pd.notna(row.coverage_start)
        and pd.notna(row.coverage_end)
    }


def backfill_headlines(
    tickers, date_from, date_to, output="news_events.csv",
    max_queries=30, pause_seconds=1.5,
):
    """Archive monthly RSS results without calling Gemini; completed windows resume safely."""
    if max_queries < 1:
        raise ValueError("max_queries en az 1 olmalıdır")
    if pause_seconds < 0:
        raise ValueError("pause_seconds negatif olamaz")
    windows = month_windows(date_from, date_to)
    completed = completed_windows(output)
    attempted = skipped = saved_headlines = failed = 0
    total = len(tickers) * len(windows)

    for ticker in tickers:
        for window_start, window_end in windows:
            key = (ticker.upper(), window_start, window_end)
            if key in completed:
                skipped += 1
                continue
            if attempted >= max_queries:
                print(
                    f"Backfill duraklatıldı: {attempted} sorgu işlendi, "
                    f"{skipped} tamamlanmış pencere atlandı. Yeniden çalıştırarak sürdür."
                )
                return {
                    "attempted": attempted, "skipped": skipped,
                    "saved_headlines": saved_headlines, "failed": failed,
                    "total_windows": total,
                }
            print(
                f"[{ticker}] RSS penceresi {window_start} .. {window_end} "
                f"({attempted + skipped + 1}/{total})"
            )
            try:
                records = capture_events(
                    [ticker.upper()], max_new=1, output=output,
                    date_from=window_start, date_to=window_end,
                    headlines_only=True, max_headlines=100,
                )
                saved_headlines += sum(
                    str(record.get("row_type", "")).lower() == "headline"
                    for record in records
                )
                coverage_row = next(
                    (record for record in records
                     if str(record.get("row_type", "")).lower() == "coverage"),
                    None,
                )
                if coverage_row and _as_bool(coverage_row.get("coverage_complete")):
                    completed.add(key)
            except Exception as exc:
                failed += 1
                print(f"[{ticker}] {window_start} .. {window_end} başarısız: {exc}")
            attempted += 1
            if pause_seconds and (attempted + skipped) < total:
                time.sleep(pause_seconds)

    print(
        f"Backfill tamamlandı: {attempted} sorgu, {skipped} önceden tamamlanmış "
        f"pencere, {saved_headlines} yeni başlık, {failed} başarısız sorgu."
    )
    return {
        "attempted": attempted, "skipped": skipped,
        "saved_headlines": saved_headlines, "failed": failed,
        "total_windows": total,
    }


def main():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        description="Google News RSS başlıklarını aylık pencerelerle, Gemini kullanmadan arşivle"
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--from-date", required=True, help="Başlangıç tarihi (YYYY-MM-DD)")
    parser.add_argument("--to-date", required=True, help="Bitiş tarihi, dahil değil (YYYY-MM-DD)")
    parser.add_argument("--output", default="news_events.csv")
    parser.add_argument(
        "--max-queries", type=int, default=30,
        help="Bu çalıştırmada en fazla kaç ticker-ay RSS sorgusu yapılacağı",
    )
    parser.add_argument("--pause-seconds", type=float, default=1.5)
    args = parser.parse_args()
    try:
        backfill_headlines(
            [ticker.upper() for ticker in args.tickers], args.from_date, args.to_date,
            args.output, args.max_queries, args.pause_seconds,
        )
    except ValueError as exc:
        parser.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
