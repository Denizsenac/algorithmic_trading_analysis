"""Fetch and classify a small batch of public headlines into a local event archive."""

import argparse
import hashlib
import json
import os
import time
from datetime import date, datetime, timezone

import pandas as pd

from llm_event_analyzer import analyze_news_event, analyze_news_events_batch
from news_fetcher import NewsFetcher


DEFAULT_TICKERS = ["THYAO.IS", "ASELS.IS", "GARAN.IS", "AAPL", "NVDA", "TSLA"]


def _event_id(title, link, public_at):
    source_key = link.strip() or f"{title.strip().casefold()}|{public_at}"
    return hashlib.sha256(source_key.encode("utf-8")).hexdigest()


def _build_event_record(headline, analysis):
    public_at = pd.to_datetime(headline.get("public_at"), utc=True, errors="coerce")
    if pd.isna(public_at):
        raise ValueError("Başlığın geçerli public_at zaman damgası yok.")
    historical_backfill = (
        headline.get("availability_basis") == "historical_publication_time_assumed"
    )
    available_at = (
        public_at.isoformat()
        if historical_backfill else datetime.now(timezone.utc).isoformat()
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
    headline_id = str(headline.get("headline_id", "")).strip()
    if not headline_id:
        headline_id = str(headline.get("event_id", "")).removeprefix("headline:")
    return {
        "event_id": headline_id,
        "headline_id": headline_id,
        "event_group_id": hashlib.sha256("|".join(group_parts).encode("utf-8")).hexdigest(),
        "row_type": "event",
        "title": headline.get("title", ""),
        "publisher": headline.get("publisher", "Unknown"),
        "source_url": headline.get("source_url", ""),
        "public_at": public_at.isoformat(),
        "first_seen_at": headline.get("first_seen_at", datetime.now(timezone.utc).isoformat()),
        "available_at": available_at,
        "availability_basis": (
            "historical_publication_time_assumed"
            if historical_backfill else "observed_live_after_analysis"
        ),
        "market": headline.get("market", ""),
        "query_ticker": headline.get("query_ticker", ""),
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


def classify_pending_headlines(output, max_new, batch_size=10, pause_seconds=4.5):
    """Classify archived raw headlines without fetching the feed a second time."""
    if max_new < 1:
        raise ValueError("max_new en az 1 olmalıdır")
    if batch_size < 1:
        raise ValueError("batch_size en az 1 olmalıdır")
    if pause_seconds < 0:
        raise ValueError("pause_seconds negatif olamaz")
    if not os.path.exists(output):
        raise RuntimeError(f"Haber arşivi bulunamadı: {output}")
    existing = pd.read_csv(output)
    required = {"event_id", "row_type", "title", "classification_status"}
    missing = required.difference(existing.columns)
    if missing:
        raise ValueError(f"Haber arşivinde eksik sütunlar var: {', '.join(sorted(missing))}")
    for column in ("classification_status", "classification_error_type"):
        if column not in existing.columns:
            existing[column] = ""
        else:
            existing[column] = existing[column].fillna("").astype(str)

    headline_rows = existing[
        (existing["row_type"].astype(str).str.lower() == "headline")
        & existing["classification_status"].astype(str).str.lower().isin({"pending", "failed"})
    ]
    known_events = set(
        existing.loc[existing["row_type"].astype(str).str.lower() == "event", "headline_id"]
        .dropna().astype(str)
    ) if "headline_id" in existing.columns else set()
    classified = 0
    changed_without_classification = False
    batch_failed = False
    work = []
    for row_index, headline in headline_rows.iterrows():
        headline_id = str(headline.get("headline_id", "")).strip()
        if not headline_id:
            headline_id = str(headline.get("event_id", "")).removeprefix("headline:")
        if headline_id in known_events:
            existing.loc[row_index, "classification_status"] = "classified"
            changed_without_classification = True
            continue
        work.append((row_index, headline.copy(), headline_id))
        if len(work) >= max_new:
            break

    batches = [work[start:start + batch_size] for start in range(0, len(work), batch_size)]
    for batch_number, batch in enumerate(batches, start=1):
        try:
            analyses = analyze_news_events_batch([
                str(headline.get("title", "")) for _, headline, _ in batch
            ])
            records = [
                _build_event_record(headline, analysis)
                for (_, headline, _), analysis in zip(batch, analyses)
            ]
        except Exception as exc:
            batch_failed = True
            for row_index, _, _ in batch:
                existing.loc[row_index, "classification_status"] = "failed"
                existing.loc[row_index, "classification_error_type"] = type(exc).__name__
            existing.to_csv(output, index=False, encoding="utf-8-sig")
            print(
                f"Gemini batch {batch_number}/{len(batches)} failed; "
                f"remaining headlines can be retried: {exc}"
            )
            break

        for (row_index, _, headline_id), event in zip(batch, records):
            existing.loc[row_index, "classification_status"] = "classified"
            existing.loc[row_index, "classification_error_type"] = ""
            known_events.add(headline_id)
            classified += 1
        existing = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
        existing.to_csv(output, index=False, encoding="utf-8-sig")
        print(
            f"Classified {classified}/{min(max_new, len(work))} headlines "
            f"({batch_number}/{len(batches)} batch; event records {len(known_events)})."
        )
        if batch_number < len(batches) and pause_seconds:
            time.sleep(pause_seconds)
    if changed_without_classification:
        existing.to_csv(output, index=False, encoding="utf-8-sig")
    if classified == 0 and not headline_rows.empty and not batch_failed:
        print("Bekleyen başlık bulunamadı; mevcut sınıflandırma durumu korunuyor.")
    else:
        print(f"Classified {classified} pending headline(s) in {output}")
    return classified


def capture_events(
    tickers, max_new, output, date_from=None, date_to=None, google_rss_only=False,
    headlines_only=False, max_headlines=100,
):
    if max_new < 1:
        raise ValueError("max_new en az 1 olmalıdır")
    if max_headlines < 1:
        raise ValueError("max_headlines en az 1 olmalıdır")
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
    new_headlines = 0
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
        if headlines_only and new_headlines >= max_headlines:
            print(f"Başlık arşivleme sınırına ({max_headlines}) ulaşıldı.")
            break
        if not headlines_only and new_classifications >= max_new:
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
        out_of_range_count = 0
        if historical_backfill and not news.empty:
            public_dates = pd.to_datetime(news["Date"], utc=True, errors="coerce")
            start_bound = pd.Timestamp(date_from, tz="UTC")
            end_bound = pd.Timestamp(date_to, tz="UTC")
            in_range = public_dates.ge(start_bound) & public_dates.lt(end_bound)
            out_of_range_count = int((~in_range).sum())
            news = news.loc[in_range].copy()
            news["Date"] = public_dates.loc[in_range]
        now = datetime.now(timezone.utc).isoformat()
        coverage_complete = True
        for _, article in news.iterrows():
            if headlines_only and new_headlines >= max_headlines:
                coverage_complete = False
                print(f"Başlık arşivleme sınırına ({max_headlines}) ulaşıldı.")
                break
            if not headlines_only and new_classifications >= max_new:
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
                if headlines_only:
                    new_headlines += 1
                else:
                    persist_pending_records()

            if headlines_only:
                print(f"Archived headline {ticker}: {title[:90]}")
                continue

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
            record = _build_event_record({
                "headline_id": event_id,
                "event_id": raw_event_id,
                "title": title,
                "publisher": str(article.get("Publisher", "Unknown")),
                "source_url": link,
                "public_at": public_at.isoformat(),
                "first_seen_at": now,
                "availability_basis": (
                    "historical_publication_time_assumed"
                    if historical_backfill else "observed_live_feed"
                ),
                "market": "bist" if ticker.endswith(".IS") else "us",
                "query_ticker": ticker.upper(),
            }, analysis)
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
        query_window = (
            f"{date_from}|{date_to}" if historical_backfill
            else f"live|{now}"
        )
        coverage_id = hashlib.sha256(
            f"coverage|{ticker.upper()}|{query_window}|{fetcher.last_source}".encode("utf-8")
        ).hexdigest()
        coverage_record = {
            "event_id": coverage_id,
            "row_type": "coverage",
            "coverage_complete": bool(coverage_complete),
            "coverage_start": date_from or "",
            "coverage_end": date_to or "",
            "query_completed_at": now,
            "result_count": len(news),
            "out_of_range_count": out_of_range_count,
            "result_limit_reached": bool(
                fetcher.last_source == "google_news_rss" and len(news) >= 20
            ),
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
        if coverage_id in seen:
            existing = existing[
                existing["event_id"].astype(str) != coverage_id
            ] if "event_id" in existing.columns else existing
            pending_records = [
                record for record in pending_records
                if str(record.get("event_id")) != coverage_id
            ]
            added_records = [
                record for record in added_records
                if str(record.get("event_id")) != coverage_id
            ]
        else:
            seen.add(coverage_id)
        pending_records.append(coverage_record)
        added_records.append(coverage_record)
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
    parser.add_argument(
        "--max-headlines", type=int, default=100,
        help="Headlines-only modeunda arşivlenecek yeni başlık üst sınırı",
    )
    parser.add_argument("--output", default="news_events.csv")
    parser.add_argument(
        "--batch-size", type=int, default=10,
        help="--classify-pending için bir Gemini isteğindeki başlık sayısı",
    )
    parser.add_argument(
        "--pause-seconds", type=float, default=4.5,
        help="Gemini batch çağrıları arasındaki bekleme süresi",
    )
    parser.add_argument("--from-date", help="Historical Google RSS range start (YYYY-MM-DD)")
    parser.add_argument("--to-date", help="Historical Google RSS range end, exclusive (YYYY-MM-DD)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--headlines-only", action="store_true",
        help="Haber başlıklarını Gemini çağırmadan arşivle; sınıflandırmayı sonra yap",
    )
    modes.add_argument(
        "--classify-pending", action="store_true",
        help="Arşivdeki pending/failed başlıkları yeniden haber çekmeden sınıflandır",
    )
    parser.add_argument(
        "--google-rss-only", action="store_true",
        help="Skip the unbounded Yahoo news call and use the 10-second Google RSS request",
    )
    args = parser.parse_args()
    try:
        if args.classify_pending:
            if args.from_date or args.to_date:
                parser.error("--classify-pending ile tarih aralığı verilmez")
            classify_pending_headlines(
                args.output, args.max_new, args.batch_size, args.pause_seconds
            )
        else:
            capture_events(
                [ticker.upper() for ticker in args.tickers], args.max_new, args.output,
                args.from_date, args.to_date, args.google_rss_only,
                headlines_only=args.headlines_only,
                max_headlines=args.max_headlines,
            )
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
