"""Compare return models across tickers using five-year chronological validation."""

import argparse
import asyncio
import json

import pandas as pd

from data_fetcher import MarketDataFetcher
from data_processor import DataProcessor
from predictor import PricePredictor, XGBRegressor
from news_event_features import attach_event_features


BIST_30 = [
    "AEFES.IS", "AKBNK.IS", "ASELS.IS", "ASTOR.IS", "BIMAS.IS", "EKGYO.IS",
    "ENKAI.IS", "EREGL.IS", "FROTO.IS", "GARAN.IS", "GUBRF.IS", "ISCTR.IS",
    "KCHOL.IS", "KRDMD.IS", "MGROS.IS", "PETKM.IS", "PGSUS.IS", "SAHOL.IS",
    "SASA.IS", "SISE.IS", "TAVHL.IS", "TCELL.IS", "THYAO.IS", "TOASO.IS",
    "TRALT.IS", "TRMET.IS", "TTKOM.IS", "TUPRS.IS", "VAKBN.IS", "YKBNK.IS",
]

# A diversified selection of Nasdaq-100 members, rather than only the app's three US shortcuts.
US_LARGE_CAP = [
    "AAPL", "ADBE", "ADI", "ADP", "AMD", "AMGN", "AMZN", "AMAT", "APP", "ARM",
    "ASML", "AVGO", "BKNG", "CEG", "CSCO", "COST", "CRWD", "GOOGL", "GOOG",
    "INTC", "META", "MSFT", "MU", "NFLX", "NVDA", "PLTR", "QCOM", "TMUS",
    "TSLA", "TXN",
]

DEFAULT_TICKERS = BIST_30 + US_LARGE_CAP


def parse_args():
    parser = argparse.ArgumentParser(description="Beş yıllık hisse bazlı model kıyaslaması")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Kıyaslanacak semboller (varsayılan: 30 BIST 30 + 30 Nasdaq-100 hissesi)")
    parser.add_argument("--output", default="model_benchmark_5y_market_features.csv",
                        help="CSV sonuç dosyası")
    parser.add_argument("--predictions-output", default="model_benchmark_5y_oof_predictions.csv",
                        help="Model seçimi için tarih bazlı walk-forward tahminleri CSV dosyası")
    parser.add_argument("--horizon", type=int, choices=(1, 5), default=1,
                        help="Tahmin ufku, işlem seansı olarak (1 veya 5)")
    parser.add_argument("--target-mode", choices=("absolute", "excess"), default="absolute",
                        help="Mutlak hisse getirisi veya piyasa üzeri fazla getiri")
    parser.add_argument("--news-events-csv", default=None,
                        help="Optional timestamped classified-event archive for a same-date ablation")
    parser.add_argument("--sector-map-json", default=None,
                        help="Optional ticker-to-sector JSON map for sector-scoped events")
    return parser.parse_args()


async def fetch_prices(ticker):
    try:
        return ticker, await MarketDataFetcher(ticker).fetch_data(period="5y")
    except Exception as exc:
        print(f"[{ticker}] Veri çekme hatası: {exc}")
        return ticker, pd.DataFrame()


def add_market_returns(stock_data, market_prices):
    market = market_prices["Close"].copy()
    market_index = pd.DatetimeIndex(market.index)
    if market_index.tz is not None:
        market_index = market_index.tz_localize(None)
    market.index = market_index.normalize()
    market = market[~market.index.duplicated(keep="last")].sort_index()
    market_features = pd.DataFrame(index=market.index)
    market_features["Market_Return_1d"] = market.pct_change(1)
    market_features["Market_Return_5d"] = market.pct_change(5)
    market_features["Benchmark_Close"] = market

    stock_index = pd.DatetimeIndex(stock_data.index)
    if stock_index.tz is not None:
        stock_index = stock_index.tz_localize(None)
    stock_index = stock_index.normalize()
    aligned = market_features.reindex(stock_index, method="ffill")
    aligned.index = stock_data.index
    return stock_data.join(aligned)


async def run_benchmark(
    tickers, return_predictions=False, horizon=1, target_mode="absolute", events=None,
    sector_map=None,
):
    # Download each market reference once, then reuse it across matching tickers.
    _, bist_index = await fetch_prices("XU100.IS")
    _, us_market = await fetch_prices("SPY")
    if bist_index.empty or us_market.empty:
        raise RuntimeError("BIST 100 (XU100.IS) veya SPY piyasa verisi alınamadı; kıyaslama durduruldu.")

    # Fetch sequentially to reduce Yahoo Finance throttling across symbols.
    fetched = []
    for ticker in tickers:
        fetched.append(await fetch_prices(ticker))
    records = []
    prediction_records = []
    for ticker, prices in fetched:
        if prices is None or prices.empty:
            print(f"[{ticker}] Veri gelmedi, atlanıyor.")
            continue

        first_date = pd.Timestamp(prices.index.min())
        if first_date.tzinfo is not None:
            first_date = first_date.tz_localize(None)
        # Yahoo's period="5y" can begin a few calendar days after the exact anniversary.
        minimum_start = pd.Timestamp.now().normalize() - pd.DateOffset(years=5) + pd.Timedelta(days=10)
        if first_date.normalize() > minimum_start:
            print(f"[{ticker}] Beş yıla yakın geçmiş yok (başlangıç {first_date:%Y-%m-%d}), atlanıyor.")
            continue

        # Haber verisi özellikle kullanılmıyor: ilk kıyas yalnızca fiyat/teknik özelliklerle.
        processor = DataProcessor(prices, pd.DataFrame())
        data = processor.calculate_indicators(processor.merge_data())
        market_prices = bist_index if ticker.endswith(".IS") else us_market
        data = add_market_returns(data, market_prices)
        if data.empty:
            print(f"[{ticker}] İndikatörler için yeterli veri yok, atlanıyor.")
            continue

        feature_sets = [("price_only", data, None)]
        if events is not None:
            market = "bist" if ticker.endswith(".IS") else "us"
            sector = (sector_map or {}).get(ticker)
            enriched = attach_event_features(data, events, ticker, market, sector=sector)
            price_on_covered_dates = data.copy()
            price_on_covered_dates["News_Feed_Available"] = enriched["News_Feed_Available"]
            feature_sets = [
                ("price_only", price_on_covered_dates, "News_Feed_Available"),
                ("price_plus_events", enriched, "News_Feed_Available"),
            ]

        for feature_set, model_data, sample_mask in feature_sets:
            print(
                f"[{ticker}] {len(data)} fiyat satırı değerlendiriliyor "
                f"(özellik seti: {feature_set})."
            )
            predictors = {}
            for model_name in ("ridge", "ridge_scaled", "elasticnet", "xgboost"):
                predictor = PricePredictor(
                    model_data, model_type=model_name, horizon=horizon,
                    target_mode=target_mode, sample_mask_column=sample_mask,
                )
                predictor.train_and_predict()
                expected_type = {
                    "ridge": "ridge",
                    "ridge_scaled": "ridge (scaled)",
                    "elasticnet": "elasticnet",
                    "xgboost": "xgboost",
                }[model_name]
                if predictor.model_type.lower() != expected_type:
                    continue
                predictors[model_name] = predictor
                metrics = predictor.validation_metrics
                if not metrics:
                    continue
                prediction_records.extend({
                    "Ticker": ticker,
                    "Horizon_Sessions": horizon,
                    "Target_Mode": target_mode,
                    "Feature_Set": feature_set,
                    "Model": model_name,
                    **row,
                } for row in predictor.validation_predictions)
                records.append({
                    "Ticker": ticker,
                    "Horizon_Sessions": horizon,
                    "Target_Mode": target_mode,
                    "Feature_Set": feature_set,
                    "Model": model_name,
                    "Validation_Samples": metrics["samples"],
                    "MAE_Pct": metrics["mae"] * 100,
                    "RMSE_Pct": metrics["rmse"] * 100,
                    "Directional_Accuracy_Pct": metrics["directional_accuracy"] * 100,
                    "Zero_Return_MAE_Pct": metrics["zero_return_mae"] * 100,
                    "Improvement_vs_Zero_Pct": (
                        (metrics["zero_return_mae"] - metrics["mae"])
                        / metrics["zero_return_mae"] * 100
                        if metrics["zero_return_mae"] else 0.0
                    ),
                    "XGB_Max_Depth": predictor.best_params.get("max_depth"),
                    "XGB_Learning_Rate": predictor.best_params.get("learning_rate"),
                    "XGB_N_Estimators": predictor.best_params.get("n_estimators"),
                    "ElasticNet_Alpha": predictor.best_params.get("alpha"),
                    "ElasticNet_L1_Ratio": predictor.best_params.get("l1_ratio"),
                })

            # Paired zero-return reference for the exact same covered dates.
            reference = (
                predictors.get("ridge") or predictors.get("ridge_scaled")
                or predictors.get("elasticnet") or predictors.get("xgboost")
            )
            if reference and reference.validation_metrics:
                metrics = reference.validation_metrics
                records.append({
                    "Ticker": ticker,
                    "Horizon_Sessions": horizon,
                    "Target_Mode": target_mode,
                    "Feature_Set": feature_set,
                    "Model": "zero_return",
                    "Validation_Samples": metrics["samples"],
                    "MAE_Pct": metrics["zero_return_mae"] * 100,
                    "RMSE_Pct": metrics["zero_return_rmse"] * 100,
                    "Directional_Accuracy_Pct": None,
                    "Zero_Return_MAE_Pct": metrics["zero_return_mae"] * 100,
                    "Improvement_vs_Zero_Pct": 0.0,
                    "XGB_Max_Depth": None,
                    "XGB_Learning_Rate": None,
                    "XGB_N_Estimators": None,
                    "ElasticNet_Alpha": None,
                    "ElasticNet_L1_Ratio": None,
                })
                prediction_records.extend({
                    "Ticker": ticker,
                    "Horizon_Sessions": horizon,
                    "Target_Mode": target_mode,
                    "Feature_Set": feature_set,
                    "Model": "zero_return",
                    **{**row, "Predicted_Return": 0.0},
                } for row in reference.validation_predictions)
    results = pd.DataFrame(records)
    if return_predictions:
        return results, pd.DataFrame(prediction_records)
    return results


def main():
    args = parse_args()
    events = None
    if args.news_events_csv:
        events = pd.read_csv(args.news_events_csv)
        if "available_at" not in events.columns or "row_type" not in events.columns:
            raise ValueError(
                "Haber arşivinde available_at ve row_type sütunları olmalı; "
                "capture_news_events.py ile üretilmiş arşivi kullan."
            )
    sector_map = None
    if args.sector_map_json:
        with open(args.sector_map_json, "r", encoding="utf-8") as f:
            sector_map = json.load(f)
    results, predictions = asyncio.run(
        run_benchmark(
            [ticker.upper() for ticker in args.tickers],
            return_predictions=True,
            horizon=args.horizon,
            target_mode=args.target_mode,
            events=events,
            sector_map=sector_map,
        )
    )
    if results.empty:
        print("Kıyaslama sonucu üretilemedi.")
        return

    results.to_csv(args.output, index=False, encoding="utf-8-sig")
    if not predictions.empty:
        predictions.to_csv(args.predictions_output, index=False, encoding="utf-8-sig")
    target_label = "hisse getirisi" if args.target_mode == "absolute" else "piyasa üzeri fazla getiri"
    print(
        f"\n{args.horizon} seanslık {target_label} sonuçları "
        "(yüzdesel getiri puanı):"
    )
    print(results.round(3).to_string(index=False))
    model_summary = (results[results["Model"].isin(
                        ["ridge", "ridge_scaled", "elasticnet", "xgboost"]
                     )]
                     .groupby(["Feature_Set", "Model"])["Improvement_vs_Zero_Pct"].median()
                     .sort_values(ascending=False))
    if not model_summary.empty:
        print("\nMedyan MAE iyileşmesi sıfır-getiri referansına göre:")
        print(model_summary.round(2).to_string())
    print(f"\nCSV kaydedildi: {args.output}")
    if not predictions.empty:
        print(f"Tarih bazlı walk-forward tahminleri kaydedildi: {args.predictions_output}")


if __name__ == "__main__":
    main()
