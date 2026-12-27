"""Small market-data API for the installable QuantAI companion."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from news_fetcher import NewsFetcher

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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("mobile_app:app", host="0.0.0.0", port=8000, reload=False)
