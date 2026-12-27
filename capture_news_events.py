"""Fetch and classify a small batch of public headlines into a local event archive."""

import argparse
import hashlib
import json
import os
import time
from datetime import date, datetime, timezone

import pandas as pd

from llm_event_analyzer import analyze_news_event
from news_fetcher import NewsFetcher


DEFAULT_TICKERS = ["THYAO.IS", "ASELS.IS", "GARAN.IS", "AAPL", "NVDA", "TSLA"]


def _event_id(title, link, public_at):
    source_key = link.strip() or f"{title.strip().casefold()}|{public_at}"
    return hashlib.sha256(source_key.encode("utf-8")).hexdigest()


def capture_events(
    tickers, max_new, output, date_from=None, date_to=None, google_rss_only=False
):
    if max_new < 1:
        raise ValueError("max_new en az 1 olmalıdır")
    if bool(date_from) != bool(date_to):
        raise ValueError("Tarih aralığı için --from-date ve --to-date birlikte verilmeli")
    historical_backfill = bool(date_from and date_to)
    if historical_backfill:
        try:
            date_from = date.fromisoformat(date_from).isoformat()
            date_to = date.fromisoformat(date_to).isoformat()
        except ValueError as exc:
            raise ValueError("Tarihler YYYY-MM-DD biçiminde olmalı") from exc
        if date_from >= date_to:
            raise ValueError("--from-date, --to-date tarihinden önce olmalı")

    existing = pd.read_csv(output) if os.path.exists(output) else pd.DataFrame()
    known_ids = set(existing.get("event_id", pd.Series(dtype=str)).dropna().astype(str))
    pending_records = []
    added_records = []
    seen = set(known_ids)
    new_classifications = 0
    available_feeds = 0
    classification_failed = False

    def persist_pending_records():
        nonlocal existing
        if not pending_records:
            return
        updated = pd.concat(
            [existing, pd.DataFrame(pending_records)], ignore_index=True
        )
        updated.drop_duplicates(subset=["event_id"], keep="first", inplace=True)
        updated.to_csv(output, index=False, encoding="utf-8-sig")
        existing = updated
        pending_records.clear()

    for ticker in tickers:
        if new_classifications >= max_new:
            print(f"Gemini bütçesi doldu; kalan hisse sorguları atlanıyor.")
            break
        fetcher = NewsFetcher(ticker)
        if google_rss_only or historical_backfill:
            news = fetcher.fetch_google_news_rss(date_from, date_to)
        else:
            news = fetcher.fetch_news()
        if fetcher.last_fetch_status != "ok":
            print(f"[{ticker}] Coverage not recorded: news feed unavailable.")
            continue
        available_feeds += 1
        now = datetime.now(timezone.utc).isoformat()
        coverage_complete = True
        for _, article in news.iterrows():
            if new_classifications >= max_new:
                coverage_complete = False
                break
            title = str(article.get("Title", "")).strip()
            public_at = pd.to_datetime(article.get("Date"), utc=True, errors="coerce")
            if not title or pd.isna(public_at):
                coverage_complete = False
                continue
            link = str(article.get("Link", "") or "").strip()
            event_id = _event_id(title, link, public_at.isoformat())
            if event_id in seen:
                continue

            raw_event_id = f"headline:{event_id}"
            if raw_event_id not in seen:
                headline_record = {
                    "event_id": raw_event_id,
                    "headline_id": event_id,
                    "row_type": "headline",
                    "title": title,
                    "publisher": str(article.get("Publisher", "Unknown")),
                    "source_url": link,
                    "public_at": public_at.isoformat(),
                    "first_seen_at": now,
                    "available_at": (
                        public_at.isoformat()
                        if historical_backfill else now
                    ),
                    "availability_basis": (
                        "historical_publication_time_assumed"
                        if historical_backfill else "observed_live_feed"
                    ),
                    "market": "bist" if ticker.endswith(".IS") else "us",
                    "query_ticker": ticker.upper(),
                    "classification_status": "pending",
                    "classification_error_type": "",
                }
                pending_records.append(headline_record)
                added_records.append(headline_record)
                seen.add(raw_event_id)
                persist_pending_records()

            try:
                analysis = analyze_news_event(title)
            except Exception as exc:
                # Stop on provider/quota errors; still persist earlier successes.
                coverage_complete = False
                classification_failed = True
                raw_mask = existing["event_id"].astype(str) == raw_event_id
                existing.loc[raw_mask, "classification_status"] = "failed"
                existing.loc[raw_mask, "classification_error_type"] = type(exc).__name__
                existing.to_csv(output, index=False, encoding="utf-8-sig")
                print(f"[{ticker}] Gemini classification failed; keeping partial archive: {exc}")
                break
            available_at = (
                public_at.isoformat()
                if historical_backfill
                else datetime.now(timezone.utc).isoformat()
            )
            event_type = str(analysis.get("event_type", "other")).strip().casefold()
            group_parts = [
                str(analysis.get("category", "other")).casefold(),
                event_type,
                str(analysis.get("impact_scope", "unclear")).casefold(),
                "|".join(sorted(str(x).casefold() for x in analysis.get("named_entities", []))),
                "|".join(sorted(str(x).upper() for x in analysis.get("affected_tickers", []))),
                public_at.date().isoformat(),
            ]
            event_group_id = hashlib.sha256("|".join(group_parts).encode("utf-8")).hexdigest()
            record = {
                "event_id": event_id,
                "headline_id": event_id,
                "event_group_id": event_group_id,
                "row_type": "event",
                "title": title,
                "publisher": str(article.get("Publisher", "Unknown")),
                "source_url": link,
                "public_at": public_at.isoformat(),
                # Keep actual collection time separate from historical publication time.
                "first_seen_at": now,
                "available_at": available_at,
                "availability_basis": (
                    "historical_publication_time_assumed"
                    if historical_backfill else "observed_live_after_analysis"
                ),
                "market": "bist" if ticker.endswith(".IS") else "us",
                "query_ticker": ticker.upper(),
                "event_detected": bool(analysis.get("event_detected", True)),
                "category": analysis.get("category", "other"),
                "event_type": event_type,
                "impact_scope": analysis.get("impact_scope", "unclear"),
                "countries": json.dumps(analysis.get("countries", []), ensure_ascii=False),
                "named_entities": json.dumps(analysis.get("named_entities", []), ensure_ascii=False),
                "affected_tickers": json.dumps(analysis.get("affected_tickers", []), ensure_ascii=False),
                "affected_sectors": json.dumps(analysis.get("affected_sectors", []), ensure_ascii=False),
                "direction": analysis.get("direction", "unclear"),
                "severity": analysis.get("severity", 0),
                "classification_confidence": analysis.get("classification_confidence", 0),
                "model": os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
                "prompt_version": "event-extraction-v2",
                "classification_status": "classified",
                "classification_error_type": "",
            }
            raw_mask = existing["event_id"].astype(str) == raw_event_id
            existing.loc[raw_mask, "classification_status"] = "classified"
            pending_records.append(record)
            added_records.append(record)
            seen.add(event_id)
            new_classifications += 1
            print(f"Classified {ticker}: {title[:90]}")
            if new_classifications < max_new:
                time.sleep(5)  # respect the free-tier request budget
        now = datetime.now(timezone.utc).isoformat()
        coverage_id = hashlib.sha256(
            f"coverage|{ticker.upper()}|{now}".encode("utf-8")
        ).hexdigest()
        coverage_record = {
            "event_id": coverage_id,
            "row_type": "coverage",
            "coverage_complete": coverage_complete,
            "title": "",
            "publisher": fetcher.last_source,
            "source_url": "",
            "public_at": now,
            "first_seen_at": now,
            "available_at": now,
            "availability_basis": "coverage_checked_at",
            "market": "bist" if ticker.endswith(".IS") else "us",
            "query_ticker": ticker.upper(),
            "event_detected": False,
            "category": "other",
            "event_type": "",
            "impact_scope": "unclear",
            "countries": "[]",
            "named_entities": "[]",
            "affected_tickers": "[]",
            "affected_sectors": "[]",
            "direction": "unclear",
            "severity": 0,
            "classification_confidence": 0,
            "model": "",
            "prompt_version": "",
        }
        pending_records.append(coverage_record)
        added_records.append(coverage_record)
        seen.add(coverage_id)
        persist_pending_records()
        print(f"[{ticker}] event/coverage checkpoint saved.")
        if classification_failed:
            print("Gemini sınıflandırması başarısız; kalan hisseler atlanıyor.")
            break

    persist_pending_records()
    if not added_records and available_feeds == 0:
        raise RuntimeError(
            "Hiçbir haber kaynağına erişilemedi; kayıt oluşturulmadı. "
            "İnternet bağlantısını ve Yahoo/Google News erişimini kontrol et."
        )
    print(f"Added {len(added_records)} new event records to {output}")
    return added_records


def main():
    parser = argparse.ArgumentParser(description="Classify and archive fresh public market headlines")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--max-new", type=int, default=10,
                        help="Maximum Gemini classifications this run")
    parser.add_argument("--output", default="news_events.csv")
    parser.add_argument("--from-date", help="Historical Google RSS range start (YYYY-MM-DD)")
    parser.add_argument("--to-date", help="Historical Google RSS range end, exclusive (YYYY-MM-DD)")
    parser.add_argument(
        "--google-rss-only", action="store_true",
        help="Skip the unbounded Yahoo news call and use the 10-second Google RSS request",
    )
    args = parser.parse_args()
    try:
        capture_events(
            [ticker.upper() for ticker in args.tickers], args.max_new, args.output,
            args.from_date, args.to_date, args.google_rss_only,
        )
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
