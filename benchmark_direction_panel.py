"""Test whether direction models transfer to tickers excluded from training."""

import argparse
import asyncio

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from benchmark_direction import (
    build_classifiers,
    summarize_direction_predictions,
)
from benchmark_direction import fetch_prices_cached
from benchmark_models import DEFAULT_TICKERS, add_market_returns
from data_processor import DataProcessor
from predictor import PricePredictor


BASE_FEATURES = (
    "Return_1d", "Return_5d", "SMA_20_Dist", "RSI_14", "Vol_20d",
    "Vol_Ratio", "Market_Return_1d", "Market_Return_5d",
)
EXTENDED_FEATURES = (
    "Return_10d", "Return_20d", "Return_60d", "SMA_50_Dist",
    "SMA_200_Dist", "Vol_Regime_5_20", "Return_1d_Volatility",
    "Market_Return_20d", "Relative_Return_1d", "Relative_Return_5d",
    "Relative_Return_20d",
)
RELATED_TICKER_FAMILIES = (frozenset(("GOOG", "GOOGL")),)


def add_extended_direction_features(frame):
    """Add past-only trend, volatility-regime, and market-relative features."""
    result = frame.copy()
    for window in (10, 20, 60):
        result[f"Return_{window}d"] = result["Close"].pct_change(window)
    for window in (50, 200):
        average = result["Close"].rolling(window).mean()
        result[f"SMA_{window}_Dist"] = result["Close"] / average - 1.0
    vol_5d = result["Return_1d"].rolling(5).std()
    result["Vol_Regime_5_20"] = vol_5d / result["Vol_20d"].replace(0, np.nan)
    result["Return_1d_Volatility"] = (
        result["Return_1d"] / result["Vol_20d"].replace(0, np.nan)
    )
    result["Market_Return_20d"] = result["Benchmark_Close"].pct_change(20)
    result["Relative_Return_1d"] = (
        result["Return_1d"] - result["Market_Return_1d"]
    )
    result["Relative_Return_5d"] = (
        result["Return_5d"] - result["Market_Return_5d"]
    )
    result["Relative_Return_20d"] = (
        result["Return_20d"] - result["Market_Return_20d"]
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Five-year pooled walk-forward benchmark with unseen-ticker tests"
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=(1, 5), default=(1, 5))
    parser.add_argument("--market", choices=("all", "bist", "us"), default="all")
    parser.add_argument("--initial-train-sessions", type=int, default=252)
    parser.add_argument("--ticker-folds", type=int, default=5)
    parser.add_argument("--time-folds", type=int, default=5)
    parser.add_argument(
        "--target-coverages", nargs="+", type=float,
        default=(0.1, 0.2, 0.3, 0.5),
        help="training-only confidence coverage targets, such as 0.1 0.2 0.3",
    )
    parser.add_argument("--price-cache-dir", default="price_cache")
    parser.add_argument("--refresh-prices", action="store_true")
    parser.add_argument("--summary-output", default="direction_panel_unseen_5y_summary.csv")
    parser.add_argument("--predictions-output", default="direction_panel_unseen_5y_oof.csv")
    parser.add_argument(
        "--selective-summary-output",
        default="direction_panel_unseen_5y_selective_summary.csv",
    )
    return parser.parse_args()


def make_ticker_folds(tickers, n_folds=5, random_state=42):
    """Keep each ticker family together in one held-out outer fold."""
    unique_tickers = sorted(set(tickers))
    if n_folds < 2:
        raise ValueError("n_folds en az 2 olmalıdır")
    n_folds = min(n_folds, len(unique_tickers))
    order = [
        str(ticker)
        for ticker in np.random.default_rng(random_state).permutation(unique_tickers)
    ]
    folds = [list(order[index::n_folds]) for index in range(n_folds)]
    for family in RELATED_TICKER_FAMILIES:
        members = [ticker for ticker in order if ticker in family]
        if len(members) < 2:
            continue
        primary = members[0]
        target_fold = next(index for index, fold in enumerate(folds) if primary in fold)
        for ticker in members[1:]:
            for fold in folds:
                if ticker in fold:
                    fold.remove(ticker)
                    break
            folds[target_fold].append(ticker)
    return folds


def filter_market_panel(panel, market):
    if market == "all":
        return panel.copy()
    is_bist = panel["Ticker"].astype(str).str.endswith(".IS")
    return panel[is_bist if market == "bist" else ~is_bist].copy()


def split_panel_fold(frame, heldout_tickers, start_date, end_date, horizon):
    """Return a purged past-only training set and a held-out-ticker test block."""
    heldout = set(heldout_tickers)
    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)
    training = frame[
        (~frame["Ticker"].isin(heldout))
        & (frame["Prediction_Date"] < start_date)
        & (frame["Target_Next_Date"] <= start_date)
    ]
    testing = frame[
        frame["Ticker"].isin(heldout)
        & (frame["Prediction_Date"] >= start_date)
        & (frame["Prediction_Date"] < end_date)
    ]
    if horizon > 1:
        testing = testing[testing["_Source_Position"] % horizon == 0]
    return training, testing


def split_calibration_fold(
    train, outer_test_start, horizon=1, validation_fraction=0.2
):
    """Create an inner chronological calibration split from available training rows."""
    dates = np.array(sorted(train["Prediction_Date"].unique()))
    if len(dates) < 100:
        return train.iloc[0:0], train.iloc[0:0]
    split_index = int(len(dates) * (1.0 - validation_fraction))
    split_index = min(max(split_index, 1), len(dates) - 1)
    validation_start = pd.Timestamp(dates[split_index])
    calibration_train = train[
        (train["Prediction_Date"] < validation_start)
        & (train["Target_Next_Date"] <= validation_start)
    ]
    calibration_valid = train[
        (train["Prediction_Date"] >= validation_start)
        & (train["Target_Next_Date"] <= pd.Timestamp(outer_test_start))
    ]
    if horizon > 1:
        calibration_valid = calibration_valid[
            calibration_valid["_Source_Position"] % horizon == 0
        ]
    return calibration_train, calibration_valid


def select_training_thresholds(
    train, features, model_name, outer_test_start, horizon=1,
    target_coverages=(0.1, 0.2, 0.3, 0.5),
):
    """Tune decision and confidence thresholds on prior training-ticker forecasts."""
    target_coverages = tuple(dict.fromkeys(target_coverages))
    if any(not 0 < coverage <= 1 for coverage in target_coverages):
        raise ValueError("target coverage 0 ile 1 arasında olmalıdır")
    no_signal_thresholds = {
        coverage: float("inf") for coverage in target_coverages
    }
    calibration_train, calibration_valid = split_calibration_fold(
        train, outer_test_start, horizon
    )
    if (
        len(calibration_train) < 100
        or len(calibration_valid) < 120
        or calibration_train["Target_Up"].nunique() < 2
        or calibration_valid["Target_Up"].nunique() < 2
    ):
        return 0.5, no_signal_thresholds

    model = build_classifiers(calibration_train["Target_Up"]).get(model_name)
    if model is None:
        return 0.5, no_signal_thresholds
    model.fit(calibration_train[features], calibration_train["Target_Up"])
    probabilities = model.predict_proba(calibration_valid[features])[:, 1]
    actual = calibration_valid["Target_Up"].to_numpy()
    candidates = np.round(np.linspace(0.25, 0.75, 21), 3)
    scores = [
        balanced_accuracy_score(actual, probabilities >= threshold)
        for threshold in candidates
    ]
    best_score = max(scores)
    tied = [
        threshold for threshold, score in zip(candidates, scores)
        if np.isclose(score, best_score)
    ]
    accuracy_threshold = float(
        min(tied, key=lambda threshold: abs(threshold - 0.5))
    )
    confidence = np.abs(probabilities - 0.5)
    confidence_thresholds = {}
    for target_coverage in target_coverages:
        confidence_threshold = float(
            np.quantile(confidence, 1.0 - target_coverage)
        )
        if confidence_threshold <= 0:
            confidence_threshold = float("inf")
        confidence_thresholds[target_coverage] = confidence_threshold
    return accuracy_threshold, confidence_thresholds


async def load_panel(tickers, horizons, cache_dir, refresh_prices=False):
    get_prices = lambda ticker: fetch_prices_cached(
        ticker, cache_dir=cache_dir, refresh=refresh_prices
    )
    _, bist_index = await get_prices("XU100.IS")
    _, us_market = await get_prices("SPY")
    if bist_index.empty or us_market.empty:
        raise RuntimeError("XU100.IS veya SPY piyasa verisi alınamadı.")

    market_frames = {"bist": bist_index, "us": us_market}
    prepared = {horizon: [] for horizon in horizons}
    minimum_start = (
        pd.Timestamp.now().normalize() - pd.DateOffset(years=5)
        + pd.Timedelta(days=10)
    )
    for ticker in tickers:
        _, prices = await get_prices(ticker)
        if prices is None or prices.empty:
            print(f"[{ticker}] Fiyat verisi yok; atlandı.")
            continue
        first_date = pd.Timestamp(prices.index.min())
        if first_date.tzinfo is not None:
            first_date = first_date.tz_localize(None)
        if first_date.normalize() > minimum_start:
            print(f"[{ticker}] 5 yıla yakın geçmiş yok; atlandı ({first_date:%Y-%m-%d}).")
            continue

        market = market_frames["bist" if ticker.endswith(".IS") else "us"]
        processor = DataProcessor(prices, pd.DataFrame())
        data = processor.calculate_indicators(processor.merge_data())
        data = add_market_returns(data, market)
        for horizon in horizons:
            predictor = PricePredictor(data, model_type="ridge", horizon=horizon)
            predictor._prepare_features()
            features = [
                feature for feature in predictor.features
                if feature != "Sentiment_Score"
            ]
            usable = add_extended_direction_features(predictor.df)
            required = list(BASE_FEATURES + EXTENDED_FEATURES)
            usable = usable.replace([np.inf, -np.inf], np.nan).dropna(
                subset=required + ["Target_Next_Return", "Target_Next_Date"]
            ).copy()
            if len(usable) < 150:
                print(f"[{ticker}] {horizon} seans için yeterli gözlem yok; atlandı.")
                continue
            usable["Target_Up"] = (usable["Target_Next_Return"] > 0).astype(int)
            dates = pd.DatetimeIndex(usable.index)
            if dates.tz is not None:
                dates = dates.tz_localize(None)
            usable["Prediction_Date"] = dates.normalize()
            target_dates = pd.to_datetime(usable["Target_Next_Date"])
            if target_dates.dt.tz is not None:
                target_dates = target_dates.dt.tz_localize(None)
            usable["Target_Next_Date"] = target_dates.dt.normalize()
            usable["Ticker"] = ticker
            prepared[horizon].append(usable)
        print(f"[{ticker}] Ortak model paneli için hazırlandı.")
    return {
        horizon: pd.concat(frames).sort_values(
            ["Prediction_Date", "Ticker"]
        ).reset_index(drop=True)
        for horizon, frames in prepared.items() if frames
    }


def run_unseen_ticker_benchmark(
    panel, horizon, initial_train_sessions=252, ticker_folds=5, time_folds=5,
    target_coverages=(0.1, 0.2, 0.3, 0.5),
):
    if panel.empty:
        raise RuntimeError(f"{horizon} seanslık panel boş.")
    base_features = [feature for feature in BASE_FEATURES if feature in panel.columns]
    extended_features = base_features + [
        feature for feature in EXTENDED_FEATURES if feature in panel.columns
    ]
    dates = np.array(sorted(panel["Prediction_Date"].unique()))
    first_test = max(40, int(initial_train_sessions))
    if len(dates) <= first_test:
        raise RuntimeError("İlk eğitim dönemi sonrasında test tarihi kalmadı.")
    time_blocks = [
        block for block in np.array_split(dates[first_test:], time_folds)
        if len(block)
    ]
    ticker_groups = make_ticker_folds(panel["Ticker"].unique(), ticker_folds)
    records = []

    for group_fold, heldout_tickers in enumerate(ticker_groups, start=1):
        for time_fold, block in enumerate(time_blocks, start=1):
            start_date = pd.Timestamp(block[0])
            end_date = pd.Timestamp(block[-1]) + pd.Timedelta(days=1)
            train, test = split_panel_fold(
                panel, heldout_tickers, start_date, end_date, horizon
            )
            if len(train) < 100 or train["Target_Up"].nunique() < 2 or test.empty:
                print(
                    f"H{horizon} group {group_fold}/{len(ticker_groups)} "
                    f"time {time_fold}/{len(time_blocks)}: yetersiz veri, atlandı."
                )
                continue

            y_train = train["Target_Up"]
            y_test = test["Target_Up"].to_numpy()
            majority = int(y_train.mean() >= 0.5)
            prediction_sets = {
                "baseline_always_up": (
                    np.ones(len(test), dtype=int), None, None, None, None
                ),
                "baseline_train_majority": (
                    np.full(len(test), majority, dtype=int), None, None, None, None
                ),
            }
            for feature_tag, model_features in (
                ("base", base_features), ("extended", extended_features)
            ):
                for model_name, model in build_classifiers(y_train).items():
                    model.fit(train[model_features], y_train)
                    probability = model.predict_proba(test[model_features])[:, 1]
                    suffix = (
                        "_pooled_unseen_ticker" if feature_tag == "base"
                        else "_extended_pooled_unseen_ticker"
                    )
                    prediction_sets[model_name + suffix] = (
                        (probability >= 0.5).astype(int), probability,
                        0.5, np.ones(len(test), dtype=bool), None,
                    )
                    if feature_tag == "extended":
                        threshold, confidence_thresholds = select_training_thresholds(
                            train, model_features, model_name, start_date, horizon,
                            target_coverages,
                        )
                        if model_name == "xgboost_classifier":
                            prediction_sets[
                                "xgboost_classifier_calibrated_extended_pooled_unseen_ticker"
                            ] = (
                                (probability >= threshold).astype(int), probability,
                                threshold, np.ones(len(test), dtype=bool), None,
                            )
                        for target_coverage, confidence_threshold in confidence_thresholds.items():
                            coverage_label = f"{target_coverage * 100:g}pct"
                            selective_name = (
                                f"{model_name}_selective_{coverage_label}_"
                                "extended_pooled_unseen_ticker"
                            )
                            prediction_sets[selective_name] = (
                                (probability >= 0.5).astype(int), probability, 0.5,
                                np.abs(probability - 0.5) >= confidence_threshold,
                                confidence_threshold,
                            )

            for model_name, (
                predicted, probability, threshold, selected, confidence_threshold
            ) in prediction_sets.items():
                for idx, (_, row) in enumerate(test.iterrows()):
                    records.append({
                        "Ticker": row["Ticker"],
                        "Horizon_Sessions": horizon,
                        "Model": model_name,
                        "Prediction_Date": row["Prediction_Date"],
                        "Target_Date": row["Target_Next_Date"],
                        "Ticker_Fold": group_fold,
                        "Time_Fold": time_fold,
                        "Training_Tickers": len(train["Ticker"].unique()),
                        "Training_Samples": len(train),
                        "Training_Label_Cutoff_Date": train["Target_Next_Date"].max(),
                        "Actual_Up": int(y_test[idx]),
                        "Predicted_Up": int(predicted[idx]),
                        "Probability_Up": (
                            float(probability[idx]) if probability is not None else np.nan
                        ),
                        "Decision_Threshold": threshold,
                        "Confidence_Threshold": confidence_threshold,
                        "Selected": (
                            bool(selected[idx]) if selected is not None else True
                        ),
                    })
            print(
                f"H{horizon} group {group_fold}/{len(ticker_groups)} "
                f"time {time_fold}/{len(time_blocks)} complete: "
                f"{start_date.date()} | {len(train)} training rows, "
                f"{len(test)} held-out predictions."
            )
    return pd.DataFrame(records)


def summarize_selective_predictions(predictions):
    """Report accuracy only for training-calibrated high-confidence decisions."""
    rows = []
    if predictions.empty:
        return pd.DataFrame(columns=[
            "Horizon_Sessions", "Model", "Samples", "Total_Samples",
            "Coverage_Pct", "Tickers", "Accuracy_Pct", "Balanced_Accuracy_Pct",
            "Median_Ticker_Accuracy_Pct",
        ])
    for (horizon, model), group in predictions.groupby(
        ["Horizon_Sessions", "Model"]
    ):
        selected = group[group["Selected"]]
        if selected.empty:
            continue
        actual = selected["Actual_Up"].astype(int).to_numpy()
        predicted = selected["Predicted_Up"].astype(int).to_numpy()
        ticker_accuracy = (
            selected.assign(
                _Correct=(selected["Actual_Up"] == selected["Predicted_Up"])
            )
            .groupby("Ticker")["_Correct"].mean()
        )
        ticker_total = group.groupby("Ticker").size()
        ticker_coverage = (
            selected.groupby("Ticker").size()
            .reindex(ticker_total.index, fill_value=0)
            / ticker_total
        )
        rows.append({
            "Horizon_Sessions": int(horizon),
            "Model": model,
            "Samples": len(selected),
            "Total_Samples": len(group),
            "Coverage_Pct": len(selected) / len(group) * 100,
            "Tickers": selected["Ticker"].nunique(),
            "Accuracy_Pct": accuracy_score(actual, predicted) * 100,
            "Balanced_Accuracy_Pct": (
                balanced_accuracy_score(actual, predicted) * 100
                if np.unique(actual).size == 2 else np.nan
            ),
            "Median_Ticker_Accuracy_Pct": ticker_accuracy.median() * 100,
            "Median_Ticker_Coverage_Pct": ticker_coverage.median() * 100,
            "Median_Confidence_Threshold": group["Confidence_Threshold"].median(),
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    panels = asyncio.run(load_panel(
        [ticker.upper() for ticker in args.tickers], args.horizons,
        args.price_cache_dir, args.refresh_prices,
    ))
    all_predictions = []
    for horizon, panel in panels.items():
        panel = filter_market_panel(panel, args.market)
        if panel["Ticker"].nunique() < 2:
            raise RuntimeError(f"{args.market} pazarında en az iki uygun hisse gerekli.")
        all_predictions.append(run_unseen_ticker_benchmark(
            panel, horizon, args.initial_train_sessions,
            args.ticker_folds, args.time_folds, args.target_coverages,
        ))
    predictions = pd.concat(all_predictions, ignore_index=True)
    selective_mask = predictions["Model"].str.contains("_selective_")
    selective_summary = summarize_selective_predictions(
        predictions[selective_mask]
    )
    summary = summarize_direction_predictions(predictions[~selective_mask])
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    predictions.to_csv(args.predictions_output, index=False, encoding="utf-8-sig")
    selective_summary.to_csv(
        args.selective_summary_output, index=False, encoding="utf-8-sig"
    )
    print("\nUnseen-ticker pooled walk-forward results (%):")
    print(summary.round(2).to_string(index=False))
    print(
        f"\nSummary: {args.summary_output}\n"
        f"Selective summary: {args.selective_summary_output}\n"
        f"Predictions: {args.predictions_output}"
    )


if __name__ == "__main__":
    main()
