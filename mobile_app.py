"""Small market-data API for the installable QuantAI companion."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import yfinance as yf
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from Backtester import Backtester
from data_fetcher import MarketDataFetcher
from data_processor import DataProcessor
from news_fetcher import NewsFetcher
from predictor import PricePredictor
from strategy_engine import StrategyEngine
from ticker_search import TickerSearch

app = FastAPI(title="QuantAI Pocket", version="1.0.0")
app.mount("/assets", StaticFiles(directory="mobile", html=False), name="assets")


@app.get("/")
def home():
    return FileResponse("mobile/index.html")


@app.get("/api/quote/{symbol}")
async def quote(symbol: str):
    ticker = symbol.upper().strip()
    if not ticker or len(ticker) > 20:
        raise HTTPException(400, "Invalid ticker")
    try:
        info = await asyncio.to_thread(lambda: yf.Ticker(ticker).fast_info)
        price = info.get("lastPrice") or info.get("last_price")
        previous = info.get("previousClose") or info.get("previous_close")
        if price is None:
            hist = await asyncio.to_thread(yf.Ticker(ticker).history, period="5d")
            if hist.empty:
                raise ValueError("No quote available")
            price = float(hist["Close"].iloc[-1])
            previous = float(hist["Close"].iloc[-2]) if len(hist) > 1 else price
        price, previous = float(price), float(previous or price)
        return {"symbol": ticker, "price": price, "previous_close": previous,
                "change_pct": (price / previous - 1) * 100 if previous else 0,
                "updated_at": datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        raise HTTPException(502, f"Quote unavailable for {ticker}") from exc


@app.get("/api/history/{symbol}")
async def price_history(symbol: str, start: str | None = None):
    ticker = symbol.upper().strip()
    if not ticker or len(ticker) > 20:
        raise HTTPException(400, "Invalid ticker")
    try:
        history = await asyncio.to_thread(yf.Ticker(ticker).history, period="1y" if not start else None, start=start, interval="1d")
        if history.empty and start:
            history = await asyncio.to_thread(yf.Ticker(ticker).history, period="1mo", interval="1d")
        if history.empty:
            raise HTTPException(404, "No price history found")
        return {"symbol": ticker, "history": [{"date": pd.Timestamp(date).strftime("%Y-%m-%d"), "Close": float(row["Close"])} for date, row in history.iterrows()]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Price history is temporarily unavailable") from exc


@app.get("/api/news/{symbol}")
async def news(symbol: str):
    ticker = symbol.upper().strip()
    try:
        frame = await asyncio.to_thread(NewsFetcher(ticker).fetch_news)
        items = []
        if frame is not None and not frame.empty:
            for row in frame.head(10).to_dict("records"):
                items.append({"title": str(row.get("Title", "")), "publisher": str(row.get("Publisher", "")),
                              "url": str(row.get("URL", row.get("Link", ""))), "date": str(row.get("Date", ""))})
        return {"symbol": ticker, "items": items}
    except Exception as exc:
        raise HTTPException(502, "News is temporarily unavailable") from exc


@app.get("/api/market-news")
async def market_news():
    return await news("SPY")


@app.get("/api/search")
async def search(q: str = Query(min_length=1, max_length=80)):
    symbol = await asyncio.to_thread(TickerSearch().search_company, q, False)
    if not symbol:
        raise HTTPException(404, "No matching ticker found")
    return {"symbol": symbol}


@app.get("/api/research/{query}")
async def research(query: str, period: str = "1y"):
    if period not in {"3mo", "6mo", "1y", "2y", "5y"}:
        raise HTTPException(400, "Unsupported period")
    raw_symbol = query.upper().strip()
    symbol = await asyncio.to_thread(TickerSearch().search_company, raw_symbol, False)
    if not symbol:
        raise HTTPException(404, f"No matching ticker found for {query}")
    market = MarketDataFetcher(symbol)
    news_fetcher = NewsFetcher(symbol)
    prices, headlines = await asyncio.gather(
        market.fetch_data(period=period),
        asyncio.to_thread(news_fetcher.fetch_news),
    )
    if prices is None or prices.empty:
        raise HTTPException(502, f"No price history available for {symbol}")

    processor = DataProcessor(prices, headlines)
    dataset = processor.calculate_indicators(processor.merge_data())
    if dataset.empty:
        raise HTTPException(502, f"Not enough data to analyze {symbol}")

    predictor = PricePredictor(dataset)
    predicted_price, target_date = await asyncio.to_thread(predictor.train_and_predict)
    predicted_return = getattr(predictor, "predicted_target_return", None)
    validation = predictor.validation_metrics or {}
    model_active = (
        predictor.model_type != "Zero-Return Baseline"
        and int(validation.get("samples", 0)) >= 30
        and validation.get("mae", float("inf")) < validation.get("zero_return_mae", float("inf"))
        and validation.get("directional_accuracy") is not None
        and validation.get("directional_accuracy", 0.0) >= 0.50
    )
    engine = StrategyEngine(dataset, ticker=symbol, predicted_return=predicted_return, model_active=model_active)
    signals = engine.generate_signals()
    decision = engine.evaluate_latest_decision()
    backtester = Backtester(signals, initial_balance=10000, use_trailing_stop=True, atr_multiplier=2.5)
    backtester.run_simulation()

    cols = [name for name in ["Close", "Volume", "SMA_20", "EMA_9", "EMA_21", "RSI_14", "ATR_14", "Sentiment_Score", "Action"] if name in signals.columns]
    rows = []
    for date, row in signals[cols].tail(180).iterrows():
        item = {"date": pd.Timestamp(date).strftime("%Y-%m-%d")}
        for column in cols:
            value = row[column]
            item[column] = value if isinstance(value, str) else (None if pd.isna(value) else float(value))
        rows.append(item)
    articles = []
    if headlines is not None and not headlines.empty:
        for article in headlines.head(15).to_dict("records"):
            title = str(article.get("Title", ""))
            articles.append({"title": title, "publisher": str(article.get("Publisher", "")), "date": str(article.get("Date", "")), "url": str(article.get("Link", "")), "sentiment": processor.get_sentiment(title)})
    trades = []
    for trade in backtester.trade_history:
        trades.append({key: (pd.Timestamp(value).strftime("%Y-%m-%d") if key == "Date" else float(value) if isinstance(value, (int, float)) else str(value)) for key, value in trade.items()})
    last = signals.iloc[-1]
    return jsonable_encoder({
        "symbol": symbol,
        "currency": "TRY" if symbol.endswith(".IS") else "USD",
        "period": period,
        "updated_at": signals.index[-1].strftime("%Y-%m-%d"),
        "price": float(last["Close"]),
        "daily_change_pct": float((last["Close"] / signals["Close"].iloc[-2] - 1) * 100) if len(signals) > 1 else 0,
        "prediction": {"price": float(predicted_price), "date": pd.Timestamp(target_date).strftime("%Y-%m-%d"), "change_pct": float((predicted_price / last["Close"] - 1) * 100), "model": predictor.model_type or "Unavailable", "validation": validation, "feature_importance": predictor.feature_importance or {}},
        "decision": decision,
        "backtest": backtester.metrics,
        "trades": trades,
        "news": articles,
        "history": rows,
        "indicators": {key: (None if pd.isna(last[key]) else float(last[key])) for key in ["SMA_20", "EMA_9", "EMA_21", "RSI_14", "ATR_14", "Sentiment_Score"] if key in signals.columns},
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mobile_app:app", host="0.0.0.0", port=8000, reload=False)
