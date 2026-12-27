"""Leakage-aware mapping of classified events to daily model features."""

import hashlib
import json
import re

import numpy as np
import pandas as pd


SCOPES = ("issuer", "sector", "market", "global")
TYPE_HASH_BINS = 16
MARKET_COUNTRIES = {
    "bist": {"tr", "turkey", "türkiye", "turkiye"},
    "us": {"us", "usa", "united states", "united states of america"},
}


def _as_values(value):
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        decoded = json.loads(text)
        if isinstance(decoded, list):
            return [str(item).strip() for item in decoded if str(item).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return [item.strip() for item in re.split(r"[|;,]", text) if item.strip()]


def _event_scope(event, ticker, market, sector=None):
    scope = str(event.get("impact_scope", event.get("scope", "unclear"))).lower()
    ticker_aliases = {ticker.upper(), ticker.upper().removesuffix(".IS")}
    affected = {item.upper() for item in _as_values(event.get("affected_tickers"))}
    if affected.intersection(ticker_aliases):
        return "issuer"
    if scope in {"issuer", "asset", "ticker"}:
        query_ticker = str(event.get("query_ticker", "")).upper()
        return "issuer" if query_ticker in ticker_aliases else None
    if scope == "sector":
        sectors = {item.casefold() for item in _as_values(event.get("affected_sectors"))}
        return "sector" if sector and sector.casefold() in sectors else None
    if scope == "global":
        return "global"
    if scope in {"country", "market", "country_market"}:
        countries = {item.casefold() for item in _as_values(event.get("countries"))}
        country = str(event.get("country", "")).casefold()
        countries.add(country)
        return "market" if countries.intersection(MARKET_COUNTRIES.get(market, set())) else None
    return None


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return bool(value)


def attach_event_features(price_data, events, ticker, market, sector=None):
    """Attach rolling event aggregates using only timestamps known before a session.

    Events without an explicit, timezone-aware `available_at` are ignored. A
    same-local-date story is assigned to the next trading session, a
    conservative rule that avoids relying on intraday close-time assumptions.
    """
    result = price_data.copy()
    sessions = pd.DatetimeIndex(result.index)
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    sessions = sessions.normalize()

    base_features = [
        f"Event_{scope}_{measure}"
        for scope in ("All", "Issuer", "Sector", "Market", "Global")
        for measure in ("Count", "Severity", "Signed")
    ] + [
        name
        for i in range(TYPE_HASH_BINS)
        for name in (
            f"Event_Type_Hash_{i:02d}",
            f"Event_Type_Direction_Hash_{i:02d}",
        )
    ]
    coverage_column = "News_Feed_Available"
    base_features.append(coverage_column)
    raw = pd.DataFrame(0.0, index=sessions, columns=base_features)

    if events is not None and not events.empty:
        if "event_group_id" in events.columns:
            events = events.copy()
            row_types = events.get(
                "row_type", pd.Series("event", index=events.index)
            ).astype(str).str.lower()
            normal_events = events[row_types == "event"].copy()
            coverage_rows = events[row_types.isin({"coverage", "headline"})]
            normal_events["_dedupe_id"] = normal_events["event_group_id"].fillna(
                normal_events.get("event_id", pd.Series("", index=normal_events.index))
            )
            normal_events.sort_values("available_at", inplace=True)
            events = pd.concat([
                normal_events.drop_duplicates("_dedupe_id", keep="first"),
                coverage_rows,
            ]).sort_index()
        aliases = {ticker.upper(), ticker.upper().removesuffix(".IS")}

        def mark_next_session(event):
            available = pd.to_datetime(
                event.get("available_at"), utc=True, errors="coerce"
            )
            if pd.isna(available):
                return
            local_date = available.tz_convert(
                "Europe/Istanbul" if market == "bist" else "America/New_York"
            ).tz_localize(None).normalize()
            pos = sessions.searchsorted(local_date, side="left")
            if pos < len(sessions) and sessions[pos] == local_date:
                pos += 1  # conservatively lag every publication by one session
            if pos < len(sessions):
                raw.loc[sessions[pos], coverage_column] = 1.0

        for _, event in events.iterrows():
            row_type = str(event.get("row_type", "event")).lower()
            query_ticker = str(event.get("query_ticker", "")).upper()
            if row_type == "coverage":
                if query_ticker not in aliases or not _as_bool(
                    event.get("coverage_complete", False)
                ):
                    continue
                start_text = str(event.get("coverage_start", "") or "").strip()
                end_text = str(event.get("coverage_end", "") or "").strip()
                capped = _as_bool(event.get("result_limit_reached", False))
                if start_text and end_text and not capped:
                    start = pd.to_datetime(start_text, errors="coerce")
                    end = pd.to_datetime(end_text, errors="coerce")
                    if pd.notna(start) and pd.notna(end) and start < end:
                        covered = (sessions >= start.normalize()) & (sessions < end.normalize())
                        raw.loc[sessions[covered], coverage_column] = 1.0
                    continue
                # A live query or capped historical month cannot establish
                # zero-news days. Mark only its observed query date if present.
                if not start_text or not end_text:
                    mark_next_session(event)
                continue
            if row_type == "headline":
                if query_ticker in aliases:
                    mark_next_session(event)
                continue
            available = pd.to_datetime(event.get("available_at"), utc=True, errors="coerce")
            if pd.isna(available):
                continue
            local_date = available.tz_convert(
                "Europe/Istanbul" if market == "bist" else "America/New_York"
            ).tz_localize(None).normalize()
            pos = sessions.searchsorted(local_date, side="left")
            if pos < len(sessions) and sessions[pos] == local_date:
                pos += 1  # always lag same-day headlines by one trading session
            if pos >= len(sessions):
                continue
            date = sessions[pos]
            if str(event.get("event_detected", "true")).lower() in {"false", "0", "no"}:
                continue
            scope = _event_scope(event, ticker, market, sector)
            if scope is None:
                continue
            severity = pd.to_numeric(event.get("severity", 0), errors="coerce")
            confidence = pd.to_numeric(
                event.get("classification_confidence", event.get("confidence", 0)),
                errors="coerce",
            )
            raw_direction = event.get("direction", 0)
            if isinstance(raw_direction, str):
                raw_direction = {
                    "positive": 1, "negative": -1,
                    "mixed": 0, "unclear": 0,
                }.get(raw_direction.strip().lower(), raw_direction)
            direction = pd.to_numeric(raw_direction, errors="coerce")
            severity = float(severity) if pd.notna(severity) else 0.0
            confidence = float(confidence) if pd.notna(confidence) else 0.0
            direction = float(direction) if pd.notna(direction) else 0.0
            magnitude = np.clip(severity, 0, 5) / 5 * np.clip(confidence, 0, 1)
            signed = magnitude * np.clip(direction, -1, 1)
            for label in ("All", scope.title()):
                raw.loc[date, f"Event_{label}_Count"] += 1
                raw.loc[date, f"Event_{label}_Severity"] += magnitude
                raw.loc[date, f"Event_{label}_Signed"] += signed

            event_type = str(event.get("event_type", "")).casefold()
            tokens = set(re.findall(r"[^\W_]+", event_type, flags=re.UNICODE))
            for token in tokens:
                bin_id = int.from_bytes(
                    hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest(), "big"
                ) % TYPE_HASH_BINS
                raw.loc[date, f"Event_Type_Hash_{bin_id:02d}"] += magnitude
                raw.loc[date, f"Event_Type_Direction_Hash_{bin_id:02d}"] += signed

    features = raw.copy()
    for column in base_features:
        if column.startswith("Event_Type_"):
            features[f"{column}_5d"] = raw[column].rolling(5, min_periods=1).sum()
        elif column.startswith("Event_"):
            features[f"{column}_5d"] = raw[column].rolling(5, min_periods=1).sum()
            features[f"{column}_20d"] = raw[column].rolling(20, min_periods=1).sum()
    features.index = result.index
    return result.join(features)
