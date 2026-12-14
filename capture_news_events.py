"""Fetch and classify a small batch of public headlines into a local event archive."""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd

from llm_event_analyzer import analyze_news_event
from news_fetcher import NewsFetcher


DEFAULT_TICKERS = ["THYAO.IS", "ASELS.IS", "GARAN.IS", "AAPL", "NVDA", "TSLA"]


def _event_id(title, link, public_at):
    source_key = link.strip() or f"{title.strip().casefold()}|{public_at}"
    return hashlib.sha256(source_key.encode("utf-8")).hexdigest()


def capture_events(tickers, max_new, output):
    existing = pd.read_csv(output) if os.path.exists(output) else pd.DataFrame()
    known_ids = set(existing.get("event_id", pd.Series(dtype=str)).dropna().astype(str))
    records = []
    seen = set(known_ids)
    new_classifications = 0
    available_feeds = 0

    for ticker in tickers:
        fetcher = NewsFetcher(ticker)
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

            try:
                analysis = analyze_news_event(title)
            except Exception as exc:
                # Stop on provider/quota errors; still persist earlier successes.
                coverage_complete = False
                print(f"[{ticker}] Gemini classification failed; keeping partial archive: {exc}")
                break
            available_at = datetime.now(timezone.utc).isoformat()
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
            records.append({
                "event_id": event_id,
                "event_group_id": event_group_id,
                "row_type": "event",
                "title": title,
                "publisher": str(article.get("Publisher", "Unknown")),
                "source_url": link,
                "public_at": public_at.isoformat(),
                # Since we first read it now, it was not usable by this app earlier.
                "first_seen_at": now,
                "available_at": available_at,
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
                "model": os.getenv("LLM_MODEL", "gemini-3.7-flash"),
                "prompt_version": "event-extraction-v2",
            })
            seen.add(event_id)
            new_classifications += 1
            print(f"Classified {ticker}: {title[:90]}")
            time.sleep(5)  # respect the free-tier request budget
        now = datetime.now(timezone.utc).isoformat()
        coverage_id = hashlib.sha256(
            f"coverage|{ticker.upper()}|{now}".encode("utf-8")
        ).hexdigest()
        records.append({
            "event_id": coverage_id,
            "row_type": "coverage",
            "coverage_complete": coverage_complete,
            "title": "",
            "publisher": fetcher.last_source,
            "source_url": "",
            "public_at": now,
            "first_seen_at": now,
            "available_at": now,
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
        })
        seen.add(coverage_id)

    if records:
        updated = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
        updated.drop_duplicates(subset=["event_id"], keep="first", inplace=True)
        updated.to_csv(output, index=False, encoding="utf-8-sig")
    elif available_feeds == 0:
        raise RuntimeError(
            "Hiçbir haber kaynağına erişilemedi; kayıt oluşturulmadı. "
            "İnternet bağlantısını ve Yahoo/Google News erişimini kontrol et."
        )
    print(f"Added {len(records)} new event records to {output}")
    return records


def main():
    parser = argparse.ArgumentParser(description="Classify and archive fresh public market headlines")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--max-new", type=int, default=10,
                        help="Maximum Gemini classifications this run")
    parser.add_argument("--output", default="news_events.csv")
    args = parser.parse_args()
    try:
        capture_events([ticker.upper() for ticker in args.tickers], args.max_new, args.output)
    except RuntimeError as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
