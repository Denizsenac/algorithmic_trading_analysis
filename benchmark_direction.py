"""Five-year walk-forward benchmark for up/down direction forecasts.

This is an experimental classification benchmark. It compares price-only
forecasts with optional news-feature forecasts and simple direction baselines.
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_models import DEFAULT_TICKERS, add_market_returns, fetch_prices
from data_processor import DataProcessor
from news_event_features import attach_event_features
from predictor import PricePredictor

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Five-year chronological up/down classification benchmark"
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=(1, 5), default=(1, 5))
    parser.add_argument(
        "--models", nargs="+",
        choices=("logistic_balanced", "random_forest_balanced", "xgboost_classifier"),
        default=None,
        help="İsteğe bağlı olarak yalnızca seçilen sınıflandırıcıları her adımda yeniden eğit",
    )
    parser.add_argument(
        "--initial-train-sessions", type=int, default=252,
        help="Başlangıç eğitimi için gereken geçmiş işlem seansı (varsayılan: 1 yıl)",
    )
    parser.add_argument("--summary-output", default="direction_benchmark_5y_summary.csv")
    parser.add_argument("--predictions-output", default="direction_benchmark_5y_oof.csv")
    parser.add_argument("--price-cache-dir", default="price_cache")
    parser.add_argument(
        "--news-events-csv", default=None,
        help="Haber/event arşivi; aynı haber kapsamındaki tarihlerde fiyat-only ve event modellerini eşler",
    )
    parser.add_argument(
        "--sector-map-json", default=None,
        help="Sektör kapsamlı haberleri hisseye bağlamak için ticker-to-sector JSON dosyası",
    )
    parser.add_argument(
        "--refresh-prices", action="store_true",
        help="Fiyat önbelleğini atla ve Yahoo Finance'ten verileri yenile",
    )
    parser.add_argument(
        "--cache-only", action="store_true",
        help="Ağ/async çağrısı yapmadan mevcut yerel fiyat cache'lerini kullan",
    )
    return parser.parse_args()


def build_classifiers(y_train):
    """Create fixed, modest models; no parameters are selected on test folds."""
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=2)
    positive = max(int(counts[1]), 1)
    negative = max(int(counts[0]), 1)
    models = {
        "logistic_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=80, max_depth=5, min_samples_leaf=10,
            class_weight="balanced_subsample", random_state=42, n_jobs=1,
        ),
    }
    if XGBClassifier is not None:
        models["xgboost_classifier"] = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=50,
            max_depth=2, learning_rate=0.025, min_child_weight=8,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=5.0,
            scale_pos_weight=negative / positive,
            random_state=42, n_jobs=1, verbosity=0,
        )
    return models


async def fetch_prices_cached(ticker, cache_dir="price_cache", refresh=False):
    """Use a local OHLCV cache so model iterations share the same price history."""
    cache_path = Path(cache_dir) / f"{ticker.upper()}.csv"
    if not refresh and cache_path.is_file():
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if not cached.empty and "Close" in cached.columns:
                exchange_tz = (
                    "Europe/Istanbul" if ticker.upper().endswith(".IS")
                    else "America/New_York"
                )
                cached.index = pd.to_datetime(cached.index, utc=True).tz_convert(
                    exchange_tz
                )
                cached.index.name = "Date"
                print(f"[{ticker}] Yerel fiyat önbelleği kullanılıyor.")
                return ticker, cached
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            print(f"[{ticker}] Önbellek okunamadı, yeniden indirilecek: {exc}")

    _, prices = await fetch_prices(ticker)
    if prices is not None and not prices.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache_path, index_label="Date")
    return ticker, prices


def select_past_probability_threshold(history, window=252, min_samples=120):
    """Choose an XGBoost direction threshold using only prior OOF forecasts."""
    if len(history) < min_samples:
        return 0.5

    recent = history[-window:]
    actual = np.asarray([item[1] for item in recent], dtype=int)
    if np.unique(actual).size < 2:
        return 0.5

    probabilities = np.asarray([item[0] for item in recent], dtype=float)
    candidates = np.round(np.linspace(0.35, 0.65, 13), 3)
    scores = [
        balanced_accuracy_score(actual, probabilities >= threshold)
        for threshold in candidates
    ]
    best_score = max(scores)
    # Prefer the standard threshold when past validation scores tie.
    best = [
        threshold for threshold, score in zip(candidates, scores)
        if np.isclose(score, best_score)
    ]
    return float(min(best, key=lambda threshold: abs(threshold - 0.5)))


def walk_forward_direction(
    data, ticker, horizon, initial_train_sessions=252, extra_features=None,
    sample_mask_column=None, feature_set="price_only", model_names=None,
):
    """Refit at each forecast origin and predict only the next direction.

    The first `initial_train_sessions` are reserved for initial training. Every
    later prediction gets a fresh expanding training set and purges labels that
    have not ended by that prediction date. Five-session origins are spaced by
    five source sessions so their target windows do not overlap.
    """
    predictor = PricePredictor(data, model_type="ridge", horizon=horizon)
    predictor._prepare_features()
    # Base features stay fixed; event features are included only in the paired
    # ablation arm. This keeps the historical price-only result comparable.
    base_features = [
        feature for feature in predictor.features
        if feature != "Sentiment_Score" and not feature.startswith("Event_")
    ]
    features = base_features + [
        feature for feature in (extra_features or [])
        if feature in predictor.df.columns and feature not in base_features
    ]
    predictor.df["Target_Up"] = (predictor.df["Target_Next_Return"] > 0).astype(float)
    clean = predictor.df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=features + ["Target_Next_Return", "Target_Next_Date"]
    ).copy()
    if sample_mask_column:
        if sample_mask_column not in clean.columns:
            return []
        clean = clean[clean[sample_mask_column].fillna(0).astype(float) > 0].copy()
    clean["Target_Up"] = (clean["Target_Next_Return"] > 0).astype(int)
    n = len(clean)
    if n < 50:
        return []

    first_test = max(40, int(initial_train_sessions))
    if n <= first_test:
        return []
    records = []
    xgb_probability_history = []
    last_test_source_position = None
    fold = 0
    for position in range(first_test, n):
        source_position = int(clean.iloc[position]["_Source_Position"])
        if (
            last_test_source_position is not None
            and source_position - last_test_source_position < horizon
        ):
            continue
        validation_start = clean.index[position]
        train = clean.iloc[:position]
        train = train[train["Target_Next_Date"] <= validation_start]
        if len(train) < 30 or train["Target_Up"].nunique() < 2:
            continue
        fold += 1
        last_test_source_position = source_position
        test = clean.iloc[[position]]
        x_train, y_train = train[features], train["Target_Up"]
        x_test, y_test = test[features], test["Target_Up"].to_numpy()
        train_majority = int(y_train.mean() >= 0.5)
        prediction_sets = {
            "baseline_always_up": (np.ones(len(test), dtype=int), None, None),
            "baseline_train_majority": (
                np.full(len(test), train_majority, dtype=int), None, None
            ),
        }
        classifiers = build_classifiers(y_train)
        if model_names is not None:
            classifiers = {
                name: model for name, model in classifiers.items()
                if name in model_names
            }
        for name, model in classifiers.items():
            model.fit(x_train, y_train)
            probabilities = model.predict_proba(x_test)[:, 1]
            prediction_sets[name] = (
                (probabilities >= 0.5).astype(int), probabilities, 0.5
            )
            if name == "xgboost_classifier":
                threshold = select_past_probability_threshold(
                    xgb_probability_history
                )
                prediction_sets["xgboost_adaptive_threshold"] = (
                    (probabilities >= threshold).astype(int), probabilities,
                    threshold,
                )

        for model_name, (predicted_up, probabilities, threshold) in (
            prediction_sets.items()
        ):
            for row_index, (_, row) in enumerate(test.iterrows()):
                records.append({
                    "Ticker": ticker,
                    "Feature_Set": feature_set,
                    "Horizon_Sessions": horizon,
                    "Fold": fold,
                    "Model": model_name,
                    "Prediction_Date": test.index[row_index],
                    "Target_Date": row["Target_Next_Date"],
                    "Training_Samples": len(train),
                    "Training_Label_Cutoff_Date": train["Target_Next_Date"].max(),
                    "Actual_Up": int(y_test[row_index]),
                    "Predicted_Up": int(predicted_up[row_index]),
                    "Probability_Up": (
                        float(probabilities[row_index])
                        if probabilities is not None else np.nan
                    ),
                    "Decision_Threshold": threshold,
                })
        if "xgboost_classifier" in prediction_sets:
            xgb_probability_history.append((
                float(prediction_sets["xgboost_classifier"][1][0]),
                int(y_test[0]),
            ))
        if fold % 100 == 0:
            print(
                f"[{ticker}] {horizon} seans: {fold} ardışık tahmin tamamlandı "
                f"(son tahmin {validation_start:%Y-%m-%d})."
            )
    return records


def summarize_direction_predictions(predictions):
    """Report accuracy, balanced accuracy, and each class recall."""
    if predictions is not None and not predictions.empty and "Market" not in predictions:
        predictions = predictions.copy()
        if "Ticker" in predictions:
            predictions["Market"] = np.where(
                predictions["Ticker"].astype(str).str.upper().str.endswith(".IS"),
                "bist", "us",
            )
        else:
            predictions["Market"] = "all"
    if predictions is not None and not predictions.empty and "Feature_Set" not in predictions:
        predictions = predictions.copy()
        predictions["Feature_Set"] = "price_only"
    columns = [
        "Feature_Set", "Market", "Horizon_Sessions", "Model", "Samples", "Tickers", "Accuracy_Pct",
        "Balanced_Accuracy_Pct", "Up_Recall_Pct", "Down_Recall_Pct",
        "Predicted_Up_Pct", "Actual_Up_Pct", "Median_Ticker_Accuracy_Pct",
        "Mean_Ticker_Balanced_Accuracy_Pct", "Median_Ticker_Balanced_Accuracy_Pct",
    ]
    if predictions is None or predictions.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (feature_set, market, horizon, model), group in predictions.groupby(
        ["Feature_Set", "Market", "Horizon_Sessions", "Model"]
    ):
        actual = group["Actual_Up"].astype(int).to_numpy()
        predicted = group["Predicted_Up"].astype(int).to_numpy()
        scored = group.assign(
            _Correct=(group["Actual_Up"].astype(int) == group["Predicted_Up"].astype(int))
        )
        ticker_accuracy = scored.groupby("Ticker")["_Correct"].mean()
        ticker_balanced = []
        for _, ticker_rows in group.groupby("Ticker"):
            ticker_actual = ticker_rows["Actual_Up"].astype(int).to_numpy()
            if len(np.unique(ticker_actual)) > 1:
                ticker_balanced.append(balanced_accuracy_score(
                    ticker_actual, ticker_rows["Predicted_Up"].astype(int).to_numpy()
                ))
        rows.append({
            "Feature_Set": feature_set,
            "Market": market,
            "Horizon_Sessions": int(horizon),
            "Model": model,
            "Samples": len(group),
            "Tickers": group["Ticker"].nunique(),
            "Accuracy_Pct": accuracy_score(actual, predicted) * 100,
            "Balanced_Accuracy_Pct": balanced_accuracy_score(actual, predicted) * 100,
            "Up_Recall_Pct": recall_score(actual, predicted, pos_label=1, zero_division=0) * 100,
            "Down_Recall_Pct": recall_score(actual, predicted, pos_label=0, zero_division=0) * 100,
            "Predicted_Up_Pct": predicted.mean() * 100,
            "Actual_Up_Pct": actual.mean() * 100,
            "Median_Ticker_Accuracy_Pct": ticker_accuracy.median() * 100,
            "Mean_Ticker_Balanced_Accuracy_Pct": (
                float(np.mean(ticker_balanced) * 100) if ticker_balanced else np.nan
            ),
            "Median_Ticker_Balanced_Accuracy_Pct": (
                float(np.median(ticker_balanced) * 100) if ticker_balanced else np.nan
            ),
        })
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["Horizon_Sessions", "Market", "Feature_Set", "Balanced_Accuracy_Pct"],
        ascending=[True, True, True, False],
    )


def _evaluate_benchmark(
    tickers, horizons, initial_train_sessions, prices_by_ticker, events=None,
    sector_map=None, model_names=None,
):
    if model_names and "xgboost_classifier" in model_names and XGBClassifier is None:
        raise RuntimeError(
            "XGBoost Classifier is unavailable; install the xgboost dependency first."
        )
    bist_index = prices_by_ticker.get("XU100.IS")
    us_market = prices_by_ticker.get("SPY")
    if bist_index is None or bist_index.empty or us_market is None or us_market.empty:
        raise RuntimeError("XU100.IS veya SPY verisi alınamadı; yön testi durduruldu.")

    rows = []
    for ticker in tickers:
        prices = prices_by_ticker.get(ticker)
        if prices is None or prices.empty:
            continue
        first_date = pd.Timestamp(prices.index.min())
        if first_date.tzinfo is not None:
            first_date = first_date.tz_localize(None)
        minimum_start = (
            pd.Timestamp.now().normalize() - pd.DateOffset(years=5)
            + pd.Timedelta(days=10)
        )
        if first_date.normalize() > minimum_start:
            print(f"[{ticker}] 5 yıla yakın veri yok; atlandı ({first_date:%Y-%m-%d}).")
            continue
        processor = DataProcessor(prices, pd.DataFrame())
        data = processor.calculate_indicators(processor.merge_data())
        reference = bist_index if ticker.endswith(".IS") else us_market
        data = add_market_returns(data, reference)
        market = "bist" if ticker.endswith(".IS") else "us"
        if events is not None and not events.empty:
            data = attach_event_features(
                data, events, ticker, market,
                sector=(sector_map or {}).get(ticker),
            )
            sample_mask = "News_Feed_Available"
            event_features = [
                column for column in data.columns if column.startswith("Event_")
            ]
            if not data[sample_mask].fillna(0).gt(0).any():
                print(f"[{ticker}] Eşleştirilmiş haber kapsamı yok; atlandı.")
                continue
            feature_sets = [
                ("price_only", []), ("price_plus_events", event_features)
            ]
        else:
            sample_mask = None
            feature_sets = [("price_only", [])]
        for horizon in horizons:
            print(f"[{ticker}] {horizon} seans yön testi hazırlanıyor.")
            for feature_set, extra_features in feature_sets:
                rows.extend(walk_forward_direction(
                    data, ticker, horizon,
                    initial_train_sessions=initial_train_sessions,
                    extra_features=extra_features,
                    sample_mask_column=sample_mask,
                    feature_set=feature_set,
                    model_names=model_names,
                ))
    return pd.DataFrame(rows)


def run_cached_benchmark(
    tickers, horizons, initial_train_sessions=252,
    price_cache_dir="price_cache", events=None, sector_map=None, model_names=None,
):
    """Run against existing local prices without starting an asyncio event loop."""
    required = list(dict.fromkeys(["XU100.IS", "SPY", *tickers]))
    prices_by_ticker = {}
    for ticker in required:
        cache_path = Path(price_cache_dir) / f"{ticker.upper()}.csv"
        if not cache_path.is_file():
            raise RuntimeError(
                f"{ticker} fiyat cache'i bulunamadı: {cache_path}. "
                "Önce ağ erişimli fiyat benchmark'ını çalıştır."
            )
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if cached.empty or "Close" not in cached.columns:
                raise ValueError("cache boş veya Close sütunu eksik")
            exchange_tz = (
                "Europe/Istanbul" if ticker.upper().endswith(".IS")
                else "America/New_York"
            )
            cached.index = pd.to_datetime(cached.index, utc=True).tz_convert(
                exchange_tz
            )
            cached.index.name = "Date"
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            raise RuntimeError(f"{ticker} fiyat cache'i okunamadı: {exc}") from exc
        prices_by_ticker[ticker.upper()] = cached
        print(f"[{ticker}] Yerel fiyat önbelleği kullanılıyor.")
    return _evaluate_benchmark(
        [ticker.upper() for ticker in tickers], horizons,
        initial_train_sessions, prices_by_ticker,
        events=events, sector_map=sector_map, model_names=model_names,
    )


async def run_benchmark(
    tickers, horizons, initial_train_sessions=252,
    price_cache_dir="price_cache", refresh_prices=False, events=None,
    sector_map=None, model_names=None,
):
    get_prices = lambda ticker: fetch_prices_cached(
        ticker, cache_dir=price_cache_dir, refresh=refresh_prices
    )
    required = list(dict.fromkeys(["XU100.IS", "SPY", *tickers]))
    prices_by_ticker = {}
    for ticker in required:
        _, prices = await get_prices(ticker)
        prices_by_ticker[ticker.upper()] = prices
    return _evaluate_benchmark(
        [ticker.upper() for ticker in tickers], horizons,
        initial_train_sessions, prices_by_ticker,
        events=events, sector_map=sector_map, model_names=model_names,
    )


def main():
    args = parse_args()
    events = (
        pd.read_csv(args.news_events_csv)
        if args.news_events_csv else None
    )
    sector_map = None
    if args.sector_map_json:
        with open(args.sector_map_json, "r", encoding="utf-8") as file:
            sector_map = json.load(file)
    tickers = [ticker.upper() for ticker in args.tickers]
    if args.cache_only:
        if args.refresh_prices:
            raise SystemExit("--cache-only ile --refresh-prices birlikte kullanılamaz.")
        predictions = run_cached_benchmark(
            tickers, args.horizons, args.initial_train_sessions,
            args.price_cache_dir, events, sector_map, args.models,
        )
    else:
        predictions = asyncio.run(run_benchmark(
            tickers, args.horizons, args.initial_train_sessions,
            args.price_cache_dir, args.refresh_prices, events, sector_map, args.models,
        ))
    if predictions.empty:
        raise SystemExit(
            "Yön testi için sonuç üretilemedi. Veri bağlantısını ve uygun hisse geçmişini kontrol et."
        )
    summary = summarize_direction_predictions(predictions)
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    predictions.to_csv(args.predictions_output, index=False, encoding="utf-8-sig")
    print("\nYukarı/aşağı walk-forward sonuçları (yüzde):")
    print(summary.round(2).to_string(index=False))
    print(f"\nÖzet: {args.summary_output}\nTahminler: {args.predictions_output}")


if __name__ == "__main__":
    main()
