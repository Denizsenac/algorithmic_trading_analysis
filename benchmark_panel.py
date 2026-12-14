"""Compare pooled and per-ticker ElasticNet on shared chronological folds."""

import argparse
import asyncio

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_models import BIST_30, US_LARGE_CAP, add_market_returns, fetch_prices
from data_processor import DataProcessor
from predictor import PricePredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Pooled vs per-ticker return model benchmark")
    parser.add_argument("--market", choices=("bist", "us"), required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--predictions-output", default=None)
    return parser.parse_args()


def build_model(params):
    return make_pipeline(
        StandardScaler(),
        ElasticNet(**params, max_iter=10000, tol=1e-4, random_state=42),
    )


PARAM_GRID = [
    {"alpha": 0.001, "l1_ratio": 0.25},
    {"alpha": 0.005, "l1_ratio": 0.25},
    {"alpha": 0.01, "l1_ratio": 0.25},
    {"alpha": 0.005, "l1_ratio": 0.75},
    {"alpha": 0.01, "l1_ratio": 0.75},
    {"alpha": 0.05, "l1_ratio": 0.75},
]
DEFAULT_PARAMS = {"alpha": 0.005, "l1_ratio": 0.25}


def tune_params(train, features, pooled):
    """Tune only on a time-ordered tail inside the already available training prefix."""
    dates = sorted(train["Prediction_Date"].unique())
    if len(dates) < 100:
        return DEFAULT_PARAMS.copy()
    split_date = dates[int(len(dates) * 0.8)]
    earlier = train[
        (train["Prediction_Date"] < split_date)
        & (train["Target_Next_Date"] <= split_date)
    ]
    later = train[train["Prediction_Date"] >= split_date]
    if len(earlier) < 100 or len(later) < 30:
        return DEFAULT_PARAMS.copy()

    scored = []
    for params in PARAM_GRID:
        model = build_model(params)
        model.fit(earlier[features], earlier["Target_Next_Return"])
        predicted = model.predict(later[features])
        temp = later[["Ticker", "Target_Next_Return"]].copy()
        temp["Predicted"] = predicted
        per_ticker = temp.groupby("Ticker").apply(
            lambda group: mean_absolute_error(group["Target_Next_Return"], group["Predicted"]),
            include_groups=False,
        )
        score = float(per_ticker.median()) if pooled and not per_ticker.empty else float(
            mean_absolute_error(later["Target_Next_Return"], predicted)
        )
        scored.append(score)
    return PARAM_GRID[int(np.argmin(scored))].copy()


async def load_market_panel(tickers, market_ticker):
    _, market_prices = await fetch_prices(market_ticker)
    if market_prices.empty:
        raise RuntimeError(f"Market reference {market_ticker} did not download")
    panel = []
    for ticker in tickers:
        _, prices = await fetch_prices(ticker)
        if prices is None or prices.empty:
            print(f"[{ticker}] No prices, skipped")
            continue
        first = pd.Timestamp(prices.index.min())
        if first.tzinfo is not None:
            first = first.tz_localize(None)
        if first.normalize() > pd.Timestamp.now().normalize() - pd.DateOffset(years=5) + pd.Timedelta(days=10):
            print(f"[{ticker}] Less than five years of history, skipped")
            continue
        processor = DataProcessor(prices, pd.DataFrame())
        data = processor.calculate_indicators(processor.merge_data())
        data = add_market_returns(data, market_prices)
        predictor = PricePredictor(data, model_type="elasticnet")
        predictor._prepare_features()
        features = [feature for feature in predictor.features if feature != "Sentiment_Score"]
        usable = predictor.df.dropna(subset=["Target_Next_Return"] + features).copy()
        if len(usable) < 150:
            print(f"[{ticker}] Too few usable observations, skipped")
            continue
        usable["Ticker"] = ticker
        usable["Prediction_Date"] = pd.DatetimeIndex(usable.index).tz_localize(None).normalize()
        usable["Target_Next_Date"] = pd.to_datetime(usable["Target_Next_Date"]).dt.tz_localize(None).dt.normalize()
        panel.append((ticker, usable, features))
    return panel


def run_panel_experiment(panel, market):
    if not panel:
        raise RuntimeError("No eligible ticker data was loaded")
    features = panel[0][2]
    if any(item[2] != features for item in panel):
        raise RuntimeError("Feature lists differ across tickers")
    frame = pd.concat([item[1] for item in panel]).sort_values(
        ["Prediction_Date", "Ticker"]
    ).reset_index(drop=True)
    dates = np.array(sorted(frame["Prediction_Date"].unique()))
    first_test_idx = max(40, int(len(dates) * 0.65))
    test_date_blocks = [
        block for block in np.array_split(dates[first_test_idx:], 5) if len(block)
    ]
    boundaries = []
    for block_idx, block in enumerate(test_date_blocks):
        start_date = pd.Timestamp(block[0])
        end_date = (
            pd.Timestamp(test_date_blocks[block_idx + 1][0])
            if block_idx + 1 < len(test_date_blocks)
            else pd.Timestamp(block[-1]) + pd.Timedelta(days=1)
        )
        boundaries.append((start_date, end_date))

    prediction_rows = []
    for fold, (start_date, end_date) in enumerate(boundaries, 1):
        # All training labels have resolved by the validation forecast date.
        train = frame[
            (frame["Prediction_Date"] < start_date)
            & (frame["Target_Next_Date"] <= start_date)
        ]
        test = frame[
            (frame["Prediction_Date"] >= start_date)
            & (frame["Prediction_Date"] < end_date)
        ]
        if train.empty or test.empty:
            continue
        pooled_params = tune_params(train, features, pooled=True)
        pooled_model = build_model(pooled_params)
        pooled_model.fit(train[features], train["Target_Next_Return"])
        pooled_predictions = pooled_model.predict(test[features])

        for ticker, ticker_test in test.groupby("Ticker", sort=False):
            ticker_train = train[train["Ticker"] == ticker]
            if len(ticker_train) < 100:
                continue
            own_params = tune_params(ticker_train, features, pooled=False)
            own_model = build_model(own_params)
            own_model.fit(ticker_train[features], ticker_train["Target_Next_Return"])
            own_predictions = own_model.predict(ticker_test[features])
            pooled_map = dict(zip(test.index, pooled_predictions))
            for idx, row in ticker_test.iterrows():
                actual = float(row["Target_Next_Return"])
                for model_name, prediction in (
                    ("pooled_elasticnet", float(pooled_map[idx])),
                    ("per_ticker_elasticnet", float(own_predictions[ticker_test.index.get_loc(idx)])),
                    ("zero_return", 0.0),
                ):
                    prediction_rows.append({
                        "Market": market,
                        "Ticker": ticker,
                        "Model": model_name,
                        "Prediction_Date": row["Prediction_Date"],
                        "Target_Date": row["Target_Next_Date"],
                        "Fold": fold,
                        "Actual_Return": actual,
                        "Predicted_Return": prediction,
                    })
        print(f"Fold {fold}/5 complete: {start_date.date()} to {end_date.date()}")

    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        raise RuntimeError("No paired out-of-sample predictions were produced")
    summaries = []
    for (ticker, model_name), group in predictions.groupby(["Ticker", "Model"]):
        actual = group["Actual_Return"].to_numpy()
        predicted = group["Predicted_Return"].to_numpy()
        summaries.append({
            "Market": market,
            "Ticker": ticker,
            "Model": model_name,
            "Validation_Samples": len(group),
            "MAE_Pct": mean_absolute_error(actual, predicted) * 100,
            "RMSE_Pct": np.sqrt(mean_squared_error(actual, predicted)) * 100,
            "Directional_Accuracy_Pct": np.mean(np.sign(actual) == np.sign(predicted)) * 100,
        })
    return pd.DataFrame(summaries), predictions


def main():
    args = parse_args()
    if args.market == "bist":
        tickers, market_ticker = BIST_30, "XU100.IS"
    else:
        tickers, market_ticker = US_LARGE_CAP, "SPY"
    panel = asyncio.run(load_market_panel(tickers, market_ticker))
    summary, predictions = run_panel_experiment(panel, args.market)
    summary_path = args.output or f"model_panel_{args.market}_summary.csv"
    predictions_path = args.predictions_output or f"model_panel_{args.market}_oof.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    print("\nPer-ticker median MAE by model (percentage points):")
    print(summary.groupby("Model")["MAE_Pct"].median().round(4).to_string())
    print(f"\nSaved {summary_path} and {predictions_path}")


if __name__ == "__main__":
    main()
