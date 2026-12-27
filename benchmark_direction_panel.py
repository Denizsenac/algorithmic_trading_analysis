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

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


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
BIST_BANK_TICKERS = frozenset({
    "AKBNK.IS", "GARAN.IS", "ISCTR.IS", "VAKBN.IS", "YKBNK.IS",
})
BIST_BANK_PEER_FEATURES = tuple(
    name
    for window in (1, 5, 20)
    for name in (
        f"BIST_Bank_Peer_Return_{window}d",
        f"BIST_Bank_Relative_Return_{window}d",
    )
)
CROSS_SECTIONAL_BREADTH_FEATURES = tuple(
    name
    for window in (1, 5)
    for name in (
        f"Peer_Up_Breadth_{window}d",
        f"Peer_Median_Return_{window}d",
        f"Peer_Return_IQR_{window}d",
    )
)
TRAILING_TRAINING_WINDOWS = (252, 504)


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


def add_bist_bank_peer_features(panel, bank_tickers=BIST_BANK_TICKERS, minimum_peers=2):
    """Add same-date bank peer returns, excluding a bank's own return.

    A peer mean is used only when at least ``minimum_peers`` other bank
    returns are available on that date. Otherwise the peer return falls back
    to zero (neutral market move), keeping the experimental feature columns
    finite for narrow ``--tickers`` selections and uneven listing histories.
    """
    result = panel.copy()
    bank_tickers = set(bank_tickers)
    bank_rows = result[result["Ticker"].isin(bank_tickers)]
    if bank_rows.empty:
        raise ValueError("BIST banka sepeti için bankaların fiyat getirileri gerekli")
    if minimum_peers < 1:
        raise ValueError("minimum_peers en az 1 olmalıdır")

    for window in (1, 5, 20):
        return_column = f"Return_{window}d"
        bank_returns = bank_rows.pivot(
            index="Prediction_Date", columns="Ticker", values=return_column
        ).sort_index()
        for ticker, row_indexes in result.groupby("Ticker").groups.items():
            peer_columns = [
                member for member in bank_returns.columns
                if member != ticker
            ] if ticker in bank_tickers else list(bank_returns.columns)
            if peer_columns:
                available_peers = bank_returns[peer_columns].count(axis=1)
                peer_returns = bank_returns[peer_columns].mean(axis=1).where(
                    available_peers >= minimum_peers, 0.0
                )
            else:
                peer_returns = pd.Series(0.0, index=bank_returns.index)

            ticker_dates = result.loc[row_indexes, "Prediction_Date"]
            peer_values = ticker_dates.map(peer_returns).fillna(0.0).to_numpy()
            peer_column = f"BIST_Bank_Peer_Return_{window}d"
            relative_column = f"BIST_Bank_Relative_Return_{window}d"
            result.loc[row_indexes, peer_column] = peer_values
            own_returns = pd.to_numeric(
                result.loc[row_indexes, return_column], errors="coerce"
            ).to_numpy()
            result.loc[row_indexes, relative_column] = np.nan_to_num(
                own_returns - peer_values, nan=0.0, posinf=0.0, neginf=0.0
            )
    return result


def add_cross_sectional_breadth_features(panel, minimum_peers=5):
    """Add leave-one-ticker-out market breadth using same-date known returns.

    BIST and US names are grouped separately. For each row, the target ticker
    is removed before calculating peer breadth, median return, and IQR. These
    are contemporaneous close-to-close features: this benchmark assumes the
    forecast is made after the prediction date's close.
    """
    if minimum_peers < 1:
        raise ValueError("minimum_peers en az 1 olmalıdır")
    required = {"Prediction_Date", "Ticker", "Return_1d", "Return_5d"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(
            "Piyasa genişliği için eksik sütunlar: " + ", ".join(sorted(missing))
        )

    result = panel.copy().reset_index(drop=True)
    result["_Breadth_Market"] = np.where(
        result["Ticker"].astype(str).str.upper().str.endswith(".IS"), "bist", "us"
    )
    group_positions = result.groupby(
        ["Prediction_Date", "_Breadth_Market"], sort=False
    ).indices.values()

    for window in (1, 5):
        returns = pd.to_numeric(result[f"Return_{window}d"], errors="coerce")
        breadth = np.zeros(len(result), dtype=float)
        peer_median = np.zeros(len(result), dtype=float)
        peer_iqr = np.zeros(len(result), dtype=float)
        values = returns.to_numpy(dtype=float)

        for positions in group_positions:
            positions = np.asarray(positions, dtype=int)
            group_values = values[positions]
            for local_position, row_position in enumerate(positions):
                peer_values = np.delete(group_values, local_position)
                peer_values = peer_values[np.isfinite(peer_values)]
                if len(peer_values) < minimum_peers:
                    continue
                breadth[row_position] = float(np.mean(peer_values > 0.0))
                peer_median[row_position] = float(np.median(peer_values))
                quartiles = np.quantile(peer_values, [0.25, 0.75])
                peer_iqr[row_position] = float(quartiles[1] - quartiles[0])

        result[f"Peer_Up_Breadth_{window}d"] = breadth
        result[f"Peer_Median_Return_{window}d"] = peer_median
        result[f"Peer_Return_IQR_{window}d"] = peer_iqr

    return result.drop(columns=["_Breadth_Market"])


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


def regression_return_to_direction(predicted_returns):
    """Convert continuous return estimates to up/down labels; zero is down."""
    return (np.asarray(predicted_returns, dtype=float) > 0.0).astype(int)


def decision_threshold_type(model_name, threshold):
    """Label the unit used by a model's decision cutoff for OOF reporting."""
    if model_name == "xgboost_regressor_sign_pooled_unseen_ticker":
        return "return_fraction"
    if threshold is None:
        return "none"
    return "probability"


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


def per_ticker_history_training(frame, ticker, outer_test_start):
    """Return one ticker's resolved history before the outer test begins."""
    outer_test_start = pd.Timestamp(outer_test_start)
    return frame[
        (frame["Ticker"] == ticker)
        & (frame["Prediction_Date"] < outer_test_start)
        & (frame["Target_Next_Date"] <= outer_test_start)
    ].copy()


def restrict_training_window(train, outer_test_start, window_sessions=None):
    """Keep only resolved rows before the outer test, optionally trailing N dates.

    Session counts are based on distinct prediction dates for each ticker, not
    the union of dates across a pooled panel. This keeps the requested window
    meaningful when tickers follow different trading calendars or have gaps.
    When a ticker has shorter history, all its available resolved past rows are
    returned.
    """
    outer_test_start = pd.Timestamp(outer_test_start)
    eligible = train[
        (train["Prediction_Date"] < outer_test_start)
        & (train["Target_Next_Date"] <= outer_test_start)
    ]
    if window_sessions is None:
        return eligible.copy()
    if window_sessions < 1:
        raise ValueError("window_sessions en az 1 olmalıdır")
    cutoffs = {}
    for ticker, ticker_rows in eligible.groupby("Ticker", sort=False):
        dates = np.sort(ticker_rows["Prediction_Date"].unique())
        if len(dates) > window_sessions:
            cutoffs[ticker] = pd.Timestamp(dates[-window_sessions])
        elif len(dates):
            cutoffs[ticker] = pd.Timestamp(dates[0])
    ticker_cutoff = eligible["Ticker"].map(cutoffs)
    eligible = eligible[eligible["Prediction_Date"] >= ticker_cutoff]
    return eligible.copy()


def split_recency_validation_fold(
    train, outer_test_start, horizon=1, validation_fraction=0.2
):
    """Split an outer training fold into past-only fit and validation rows."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction 0 ile 1 arasında olmalıdır")
    eligible = restrict_training_window(train, outer_test_start)
    dates = np.sort(eligible["Prediction_Date"].unique())
    empty = eligible.iloc[0:0].copy()
    if len(dates) < 100:
        return None, empty, empty

    split_index = min(
        max(int(len(dates) * (1.0 - validation_fraction)), 1), len(dates) - 1
    )
    validation_start = pd.Timestamp(dates[split_index])
    calibration_train = eligible[
        (eligible["Prediction_Date"] < validation_start)
        & (eligible["Target_Next_Date"] <= validation_start)
    ]
    calibration_valid = eligible[
        (eligible["Prediction_Date"] >= validation_start)
        & (eligible["Target_Next_Date"] <= pd.Timestamp(outer_test_start))
    ]
    if horizon > 1 and "_Source_Position" in calibration_valid:
        calibration_valid = calibration_valid[
            calibration_valid["_Source_Position"] % horizon == 0
        ]
    return validation_start, calibration_train.copy(), calibration_valid.copy()


def select_past_only_recency_window(
    train, features, outer_test_start, horizon=1,
    validation_fraction=0.2, min_train_rows=100, min_validation_rows=100,
):
    """Select a fixed training window using only a chronological inner fold.

    Candidate order is intentional: expanding history wins score ties, then
    the 252-session window, then the 504-session window.
    """
    validation_start, calibration_train, calibration_valid = (
        split_recency_validation_fold(
            train, outer_test_start, horizon, validation_fraction
        )
    )
    scores = {}
    if (
        validation_start is None
        or len(calibration_valid) < min_validation_rows
        or calibration_valid["Target_Up"].nunique() < 2
    ):
        return None, scores

    best_window = None
    best_score = -np.inf
    for window_sessions in (None, *TRAILING_TRAINING_WINDOWS):
        window_train = restrict_training_window(
            calibration_train, validation_start, window_sessions
        )
        if (
            len(window_train) < min_train_rows
            or window_train["Target_Up"].nunique() < 2
        ):
            continue
        model = build_classifiers(
            window_train["Target_Up"]
        ).get("xgboost_classifier")
        if model is None:
            return None, scores
        model.fit(window_train[features], window_train["Target_Up"])
        predicted = (
            model.predict_proba(calibration_valid[features])[:, 1] >= 0.5
        ).astype(int)
        score = balanced_accuracy_score(
            calibration_valid["Target_Up"], predicted
        )
        scores[window_sessions] = float(score)
        if score > best_score + 1e-12:
            best_window = window_sessions
            best_score = score
    return best_window, scores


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


def rolling_calibration_folds(
    train, outer_test_start, horizon=1, n_folds=3, initial_fraction=0.5
):
    """Build expanding, non-overlapping calibration forecasts from past rows only."""
    dates = np.array(sorted(train["Prediction_Date"].unique()))
    if n_folds < 1 or not 0 < initial_fraction < 1 or len(dates) < 100:
        return []

    first_validation = min(
        max(int(len(dates) * initial_fraction), 1), len(dates) - 1
    )
    validation_dates = dates[first_validation:]
    blocks = [block for block in np.array_split(validation_dates, n_folds) if len(block)]
    outer_test_start = pd.Timestamp(outer_test_start)
    folds = []

    for index, block in enumerate(blocks):
        validation_start = pd.Timestamp(block[0])
        validation_end = (
            pd.Timestamp(blocks[index + 1][0])
            if index + 1 < len(blocks)
            else outer_test_start
        )
        fold_train = train[
            (train["Prediction_Date"] < validation_start)
            & (train["Target_Next_Date"] <= validation_start)
        ]
        fold_valid = train[
            (train["Prediction_Date"] >= validation_start)
            & (train["Prediction_Date"] < validation_end)
            & (train["Target_Next_Date"] <= validation_end)
        ]
        if horizon > 1:
            fold_valid = fold_valid[
                fold_valid["_Source_Position"] % horizon == 0
            ]
        folds.append((validation_start, validation_end, fold_train, fold_valid))
    return folds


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
    calibration_predictions = []
    for _, _, calibration_train, calibration_valid in rolling_calibration_folds(
        train, outer_test_start, horizon
    ):
        if (
            len(calibration_train) < 100
            or len(calibration_valid) < 120
            or calibration_train["Target_Up"].nunique() < 2
            or calibration_valid["Target_Up"].nunique() < 2
        ):
            continue
        model = build_classifiers(calibration_train["Target_Up"]).get(model_name)
        if model is None:
            continue
        model.fit(calibration_train[features], calibration_train["Target_Up"])
        probabilities = model.predict_proba(calibration_valid[features])[:, 1]
        calibration_predictions.append(
            (probabilities, calibration_valid["Target_Up"].to_numpy())
        )
    if not calibration_predictions:
        # Preserve a small-data fallback without using outer-test rows.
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
        calibration_predictions.append((
            model.predict_proba(calibration_valid[features])[:, 1],
            calibration_valid["Target_Up"].to_numpy(),
        ))

    probabilities = np.concatenate([fold[0] for fold in calibration_predictions])
    actual = np.concatenate([fold[1] for fold in calibration_predictions])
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
    panel = add_cross_sectional_breadth_features(panel)
    base_features = [feature for feature in BASE_FEATURES if feature in panel.columns]
    extended_features = base_features + [
        feature for feature in EXTENDED_FEATURES if feature in panel.columns
    ]
    feature_sets = [
        ("base", base_features),
        ("extended", extended_features),
        (
            "extended_breadth",
            extended_features + list(CROSS_SECTIONAL_BREADTH_FEATURES),
        ),
    ]
    if all(feature in panel.columns for feature in BIST_BANK_PEER_FEATURES):
        feature_sets.append((
            "extended_sector",
            extended_features + list(BIST_BANK_PEER_FEATURES),
        ))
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
            training_metadata_by_model = {
                name: {
                    "Training_Samples": len(train),
                    "Training_Tickers": train["Ticker"].nunique(),
                    "Training_Label_Cutoff_Date": train["Target_Next_Date"].max(),
                    "Training_Window_Sessions": np.nan,
                }
                for name in prediction_sets
            }
            predicted_returns_by_model = {}
            regression_train = train.dropna(
                subset=base_features + ["Target_Next_Return"]
            )
            if (
                XGBRegressor is not None
                and len(regression_train) >= 100
            ):
                return_model = XGBRegressor(
                    objective="reg:squarederror",
                    eval_metric="rmse",
                    n_estimators=50,
                    max_depth=2,
                    learning_rate=0.025,
                    min_child_weight=8,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=1,
                    verbosity=0,
                )
                return_model.fit(
                    regression_train[base_features],
                    regression_train["Target_Next_Return"],
                )
                predicted_returns = np.asarray(
                    return_model.predict(test[base_features]), dtype=float
                )
                model_name = "xgboost_regressor_sign_pooled_unseen_ticker"
                prediction_sets[model_name] = (
                    regression_return_to_direction(predicted_returns),
                    None,
                    0.0,
                    np.ones(len(test), dtype=bool),
                    None,
                )
                predicted_returns_by_model[model_name] = predicted_returns
                training_metadata_by_model[model_name] = {
                    "Training_Samples": len(regression_train),
                    "Training_Tickers": regression_train["Ticker"].nunique(),
                    "Training_Label_Cutoff_Date": (
                        regression_train["Target_Next_Date"].max()
                    ),
                    "Training_Window_Sessions": np.nan,
                }
            for feature_tag, model_features in feature_sets:
                for model_name, model in build_classifiers(y_train).items():
                    model.fit(train[model_features], y_train)
                    probability = model.predict_proba(test[model_features])[:, 1]
                    suffix = {
                        "base": "_pooled_unseen_ticker",
                        "extended": "_extended_pooled_unseen_ticker",
                        "extended_breadth": "_extended_breadth_pooled_unseen_ticker",
                        "extended_sector": "_extended_sector_pooled_unseen_ticker",
                    }[feature_tag]
                    prediction_sets[model_name + suffix] = (
                        (probability >= 0.5).astype(int), probability,
                        0.5, np.ones(len(test), dtype=bool), None,
                    )
                    if feature_tag == "base" and model_name == "xgboost_classifier":
                        threshold, confidence_thresholds = select_training_thresholds(
                            train, model_features, model_name, start_date, horizon,
                            target_coverages,
                        )
                        calibrated_name = (
                            "xgboost_classifier_calibrated_base_"
                            "pooled_unseen_ticker"
                        )
                        prediction_sets[calibrated_name] = (
                            (probability >= threshold).astype(int), probability,
                            threshold, np.ones(len(test), dtype=bool), None,
                        )
                        for target_coverage, confidence_threshold in (
                            confidence_thresholds.items()
                        ):
                            coverage_label = f"{target_coverage * 100:g}pct"
                            selective_name = (
                                f"xgboost_classifier_selective_{coverage_label}_"
                                "base_pooled_unseen_ticker"
                            )
                            prediction_sets[selective_name] = (
                                (probability >= 0.5).astype(int), probability, 0.5,
                                np.abs(probability - 0.5) >= confidence_threshold,
                                confidence_threshold,
                            )
                    if feature_tag in {"extended", "extended_sector"}:
                        threshold, confidence_thresholds = select_training_thresholds(
                            train, model_features, model_name, start_date, horizon,
                            target_coverages,
                        )
                        if model_name == "xgboost_classifier":
                            calibrated_name = (
                                "xgboost_classifier_calibrated_extended_pooled_unseen_ticker"
                                if feature_tag == "extended"
                                else "xgboost_classifier_calibrated_extended_sector_pooled_unseen_ticker"
                            )
                            prediction_sets[
                                calibrated_name
                            ] = (
                                (probability >= threshold).astype(int), probability,
                                threshold, np.ones(len(test), dtype=bool), None,
                            )
                        for target_coverage, confidence_threshold in confidence_thresholds.items():
                            coverage_label = f"{target_coverage * 100:g}pct"
                            selective_name = (
                                f"{model_name}_selective_{coverage_label}_"
                                f"{feature_tag}_pooled_unseen_ticker"
                            )
                            prediction_sets[selective_name] = (
                                (probability >= 0.5).astype(int), probability, 0.5,
                                np.abs(probability - 0.5) >= confidence_threshold,
                                confidence_threshold,
                            )
            for name in prediction_sets:
                training_metadata_by_model.setdefault(name, {
                    "Training_Samples": len(train),
                    "Training_Tickers": train["Ticker"].nunique(),
                    "Training_Label_Cutoff_Date": (
                        train["Target_Next_Date"].max()
                    ),
                    "Training_Window_Sessions": np.nan,
                })
            for window_sessions in TRAILING_TRAINING_WINDOWS:
                window_train = restrict_training_window(
                    train, start_date, window_sessions
                )
                if (
                    len(window_train) < 100
                    or window_train["Target_Up"].nunique() < 2
                ):
                    continue
                xgb_model = build_classifiers(
                    window_train["Target_Up"]
                ).get("xgboost_classifier")
                if xgb_model is None:
                    continue
                xgb_model.fit(
                    window_train[base_features], window_train["Target_Up"]
                )
                probability = xgb_model.predict_proba(test[base_features])[:, 1]
                model_name = (
                    f"xgboost_classifier_trailing_{window_sessions}_"
                    "pooled_unseen_ticker"
                )
                prediction_sets[model_name] = (
                    (probability >= 0.5).astype(int), probability,
                    0.5, np.ones(len(test), dtype=bool), None,
                )
                training_metadata_by_model[model_name] = {
                    "Training_Samples": len(window_train),
                    "Training_Tickers": window_train["Ticker"].nunique(),
                    "Training_Label_Cutoff_Date": (
                        window_train["Target_Next_Date"].max()
                    ),
                    "Training_Window_Sessions": window_sessions,
                }

            selected_window, validation_window_scores = (
                select_past_only_recency_window(
                    train, base_features, start_date, horizon
                )
            )
            nested_train = restrict_training_window(
                train, start_date, selected_window
            )
            if (
                len(nested_train) >= 100
                and nested_train["Target_Up"].nunique() >= 2
            ):
                nested_model = build_classifiers(
                    nested_train["Target_Up"]
                ).get("xgboost_classifier")
                if nested_model is not None:
                    nested_model.fit(
                        nested_train[base_features], nested_train["Target_Up"]
                    )
                    probability = nested_model.predict_proba(
                        test[base_features]
                    )[:, 1]
                    model_name = (
                        "xgboost_classifier_nested_recency_"
                        "pooled_unseen_ticker"
                    )
                    prediction_sets[model_name] = (
                        (probability >= 0.5).astype(int), probability,
                        0.5, np.ones(len(test), dtype=bool), None,
                    )
                    selected_window_name = (
                        "expanding" if selected_window is None
                        else f"trailing_{selected_window}"
                    )
                    training_metadata_by_model[model_name] = {
                        "Training_Samples": len(nested_train),
                        "Training_Tickers": nested_train["Ticker"].nunique(),
                        "Training_Label_Cutoff_Date": (
                            nested_train["Target_Next_Date"].max()
                        ),
                        "Training_Window_Sessions": selected_window,
                        "Selected_Training_Window": selected_window_name,
                        "Validation_BA_Expanding": validation_window_scores.get(
                            None, np.nan
                        ),
                        "Validation_BA_Trailing_252": validation_window_scores.get(
                            252, np.nan
                        ),
                        "Validation_BA_Trailing_504": validation_window_scores.get(
                            504, np.nan
                        ),
                    }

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
                        **training_metadata_by_model[model_name],
                        "Actual_Up": int(y_test[idx]),
                        "Predicted_Up": int(predicted[idx]),
                        "Probability_Up": (
                            float(probability[idx]) if probability is not None else np.nan
                        ),
                        "Predicted_Return": (
                            float(predicted_returns_by_model[model_name][idx])
                            if model_name in predicted_returns_by_model else np.nan
                        ),
                        "Actual_Next_Return": (
                            float(row["Target_Next_Return"])
                            if model_name in predicted_returns_by_model else np.nan
                        ),
                        "Decision_Threshold": threshold,
                        "Decision_Threshold_Type": decision_threshold_type(
                            model_name, threshold
                        ),
                        "Confidence_Threshold": confidence_threshold,
                        "Selected": (
                            bool(selected[idx]) if selected is not None else True
                        ),
                    })
            for ticker, ticker_test in test.groupby("Ticker", sort=False):
                ticker_train = per_ticker_history_training(
                    panel, ticker, start_date
                )
                if (
                    len(ticker_train) < 100
                    or ticker_train["Target_Up"].nunique() < 2
                ):
                    continue
                ticker_model = build_classifiers(
                    ticker_train["Target_Up"]
                ).get("xgboost_classifier")
                if ticker_model is None:
                    continue
                ticker_model.fit(
                    ticker_train[base_features], ticker_train["Target_Up"]
                )
                ticker_probability = ticker_model.predict_proba(
                    ticker_test[base_features]
                )[:, 1]
                for idx, (_, row) in enumerate(ticker_test.iterrows()):
                    records.append({
                        "Ticker": row["Ticker"],
                        "Horizon_Sessions": horizon,
                        "Model": "xgboost_classifier_per_ticker_history",
                        "Prediction_Date": row["Prediction_Date"],
                        "Target_Date": row["Target_Next_Date"],
                        "Ticker_Fold": group_fold,
                        "Time_Fold": time_fold,
                        "Training_Tickers": 1,
                        "Training_Samples": len(ticker_train),
                        "Training_Label_Cutoff_Date": (
                            ticker_train["Target_Next_Date"].max()
                        ),
                        "Training_Window_Sessions": np.nan,
                        "Actual_Up": int(row["Target_Up"]),
                        "Predicted_Up": int(ticker_probability[idx] >= 0.5),
                        "Probability_Up": float(ticker_probability[idx]),
                        "Decision_Threshold": 0.5,
                        "Decision_Threshold_Type": "probability",
                        "Confidence_Threshold": np.nan,
                        "Selected": True,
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
        if args.market == "bist":
            panel = add_bist_bank_peer_features(panel)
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
