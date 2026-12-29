# 🚀 QuantAI: Algorithmic Trading & AI Market Intelligence Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Version" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/GitHub_Actions-CI_Passed-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <b>A next-generation quantitative trading and financial analysis terminal</b> designed for <b>Borsa Istanbul (BIST)</b> and <b>Global Markets (US Equities, Tech, Crypto)</b>. It harmonizes multi-timeframe technical momentum indicators, real-time news sentiment NLP, and stationary-return machine learning into a unified decision matrix.
</p>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Quantitative & Mathematical Architecture](#-quantitative--mathematical-architecture)
- [Project Architecture & Directory Structure](#-project-architecture--directory-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Running Offline Unit Tests](#-running-offline-unit-tests)
- [Development Roadmap](#-development-roadmap)
- [Legal & Regulatory Disclaimer](#-legal--regulatory-disclaimer)
- [Author & Contribution](#-author--contribution)

---

## 💡 Overview

In modern algorithmic trading, relying exclusively on technical indicators leads to severe whipsaws during market regime shifts, while relying solely on news headlines results in delayed trade execution.

**QuantAI** solves this challenge through an asynchronous hybrid pipeline:
1. **Market Data Pipeline:** Asynchronously streams historical OHLCV data via Yahoo Finance.
2. **Real-Time News NLP Stream:** Scrapes live headlines using Yahoo Finance and an automated **Google News RSS Fallback** engine when primary APIs face rate-limits or geographic bans.
3. **Hybrid Decision Engine:** Combines dual-trend confirmation (EMA 9/21 cross + SMA 20 filter) and Wilder's Smoothed RSI (14) with VADER sentiment scores to generate high-probability BUY/SELL signals.
4. **Dynamic Risk Control:** Mitigates drawdowns and locks in floating profits using a volatility-adaptive **ATR Trailing Stop** (`atr_multiplier=2.5`). Close-derived signals execute at the next session open in backtests; stop checks use intraday OHLC and the prior session ATR.
5. **Stationary AI Predictor:** Avoids spurious random-walk correlations by predicting **percentage returns** rather than raw price levels.

---

## ⚡ Key Features

- **🌐 Universal Ticker Resolution:** Smart fuzzy search supporting company names (e.g., `Turkish Airlines`, `Apple`, `NVIDIA`) and ticker symbols (`THYAO.IS`, `AAPL`, `NVDA`, `TSLA`).
- **🎨 Layered Modern Fintech UI (Streamlit & Plotly):**
  - **Layer 1 (Gateway & Onboarding):** High-contrast regulatory disclaimer, module previews, and instant access.
  - **Layer 2 (Search & Launchpad):** Clean search interface with one-click popular BIST 30 and US tech chip shortcuts. No unwanted automatic requests.
  - **Layer 3 (Live Terminal):** Interactive Plotly candlestick charts with volume bars, technical overlays, trade markers, backtest performance KPIs, and feature-weight transparency.
- **🛡️ Sentiment Guard Algorithm:** Excludes the sentiment feature from model training when news observations are sparse, reducing the chance of fitting noise.
- **⚡ Resilient Google News RSS Fallback:** Zero-configuration, zero-API-key fallback ensuring uninterrupted sentiment analysis even when third-party services are throttled. News is conservatively assigned to the next available market session to avoid same-day close leakage.
- **🧪 Offline CI Test Suite:** A network-independent test suite checks core data, signal, backtest, and prediction flows in GitHub Actions CI across Python 3.11 and 3.12.

---

## 📐 Quantitative & Mathematical Architecture

### 1. Stationary Percentage Return Formulation
Regressing raw non-stationary price series ($Close_t$) against lagged indicators creates spurious correlation and a misleading $R^2 \approx 0.99$ illusion with random directional hit rates (~44%). QuantAI enforces strict statistical stationarity by modeling next-day percentage returns:

$$\text{Target\_Next\_Return}_{t} = \frac{\text{Close}_{t+1} - \text{Close}_t}{\text{Close}_t}$$

### 2. Wilder's Smoothed RSI (14-Period)
QuantAI implements Welles Wilder's original exponential smoothing for Average Gain and Average Loss, eliminating the distortion caused by standard simple moving average implementations:

$$\text{Smoothed Gain}_t = \frac{\text{Smoothed Gain}_{t-1} \times 13 + \text{Gain}_t}{14}$$

$$\text{RSI} = 100 - \left( \frac{100}{1 + \frac{\text{Smoothed Gain}}{\text{Smoothed Loss}}} \right)$$

### 3. Volatility-Adaptive Dynamic ATR Trailing Stop
Rather than using static percentage stops that trigger prematurely during volatile market swings, QuantAI recalculates stop thresholds dynamically based on the 14-day True Range:

$$\text{Stop Level}_t = \max(\text{Stop Level}_{t-1}, \; \text{Peak Price} - [\text{ATR}_{14} \times \alpha])$$

*(where $\alpha$ is the user-configured ATR multiplier, defaulting to $2.5$)*.

---

## 📂 Project Architecture & Directory Structure

```text
algorithmic_trading_analysis/
├── app.py                 # Interactive Streamlit terminal & visualization dashboard
├── main.py                # Command-line interface for headless quantitative execution
├── Backtester.py          # Trade simulator with ATR Trailing Stop, Win Rate, and Max Drawdown
├── strategy_engine.py     # Hybrid signal generator (Dual-EMA, SMA20, RSI, Sentiment)
├── predictor.py           # XGBoost/Ridge return prediction and walk-forward validation
├── benchmark_models.py    # Five-year return-target benchmark (price-only)
├── benchmark_panel.py    # Pooled vs per-ticker ElasticNet experiment (no news)
├── capture_news_events.py # Classify and archive new public headlines
├── news_event_features.py # Map timestamped events to leakage-aware model features
├── event_intelligence.py # Source-backed political, macro, and market event records
├── llm_event_analyzer.py # Gemini open-vocabulary news event extraction
├── data_processor.py      # Technical indicator calculation, feature engineering & data alignment
├── data_fetcher.py        # Asynchronous market data fetcher with SSL self-healing
├── news_fetcher.py        # Dual-engine financial news scraper (Yahoo Finance + Google News RSS)
├── ticker_search.py       # Exact and fuzzy symbol resolver with offline fallback
├── visualizer.py          # Plotly interactive candlestick chart builder (HTML export)
├── test_project.py        # Mocked, network-independent offline test suite (runs in 0.1s)
├── requirements.txt       # Environment dependencies with flexible version ranges
└── .github/workflows/     # Automated GitHub Actions CI workflow
```

---

## 📱 QuantAI Pocket (installable mobile app)

The default experience is a lightweight, English-language progressive web app for a personal stock and fund watchlist. Each asset can be marked as a BIST or US listing and use TRY or USD. Record a position by entering an amount and choosing whether it is a new addition, profit, or loss. Asset cards show price change since the asset was added. It also includes an investment budget, price alerts, watchlist and market headlines, and browser notifications while the app is open. Watchlist and portfolio settings stay in the browser on that device. Market quotes and headlines use Yahoo Finance and may be delayed.

Run the mobile app and API from the project root:

```bash
python mobile_app.py
```

Open `http://localhost:8000` on the computer for local development. To install on a phone, deploy the app behind HTTPS and open that HTTPS address on the phone; secure HTTPS is required by mobile browsers for PWA installation and notifications. Price and headline checks run while the app is open; background push notifications need a hosted deployment with push credentials. The older QuantAI research and backtesting terminal remains available separately at `http://localhost:8501` by running `streamlit run app.py`.

The installable app files live in `mobile/`; the small FastAPI market-data service is `mobile_app.py`.

### Android APK

The Android wrapper is in `mobile/android/`. Pushes that change the Android or mobile app files build a debug APK in GitHub Actions. Download the `quantai-pocket-apk` artifact from the **Build Android APK** workflow run.

The APK connects to the FastAPI service running on your computer. Start it with `python mobile_app.py`, keep the phone and computer on the same Wi-Fi, find the computer's IPv4 address with `ipconfig`, then enter `http://<computer-ip>:8000` when the APK opens. Allow Python through Windows Firewall if prompted. The computer must remain on while the phone app fetches quotes and news.

### Research outputs

Benchmark CSVs are kept under `results/direction/`, `results/models/`, and `results/news/`. They are versioned with the repository and are not ignored by Git.

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.11, 3.12, or 3.14
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/Denizsenac/algorithmic_trading_analysis.git
cd algorithmic_trading_analysis
```

### 2. Set Up a Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Web Trading Terminal (Streamlit)
```bash
streamlit run app.py
```
Your browser will automatically open **`http://localhost:8501`**.

### 5. Run in Console Mode (Optional)
```bash
python main.py
```

---

## 🧪 Running Offline Unit Tests

The repository includes a dedicated unit test suite that validates feature calculation, signal generation, backtesting execution, and machine learning convergence without calling external APIs:

```bash
python test_project.py
```
*Expected execution time: **~0.10s** (All tests green).*

## 📈 Five-Year Model Benchmark

Compare Ridge, standardized Ridge, tuned ElasticNet, and XGBoost against a zero-return reference across 30 current BIST 30 constituents and a diversified selection of 30 Nasdaq-100 stocks. This command requests five years of daily prices from Yahoo Finance and skips symbols without at least five years of history. BIST stocks receive BIST 100 daily and five-day returns; US stocks receive SPY daily and five-day returns. News/NLP remains excluded. Models are trained separately per ticker on the same expanding chronological folds. Scalers and ElasticNet parameter selection are fit only on each training prefix. The run saves aggregate metrics and date-level out-of-fold predictions for paired analysis.

```bash
python benchmark_models.py
```

Choose a smaller ticker set or custom output paths with `--tickers`, `--output`, and `--predictions-output`. Results are saved to `model_benchmark_5y_market_features.csv`; paired validation predictions are saved to `model_benchmark_5y_oof_predictions.csv`. Both generated files are excluded from Git; the previous price-only report remains in `model_benchmark_5y.csv`.

The app's `auto` mode no longer assumes XGBoost is best just because it is installed. It selects an ML candidate only if its walk-forward MAE improves on the zero-return baseline by at least 1% and it beats that baseline in at least 60% of the validation blocks; otherwise it forecasts no change. The same validation blocks are used for this choice, so these displayed metrics are model-selection evidence, not an independent test. A future forward paper-prediction period is still needed for independent confirmation.

### Latest-bar hybrid decision summary

The terminal displays a separate advisory decision for the latest bar using the technical/sentiment signal, the next-session return forecast, and an optional Gemini event classification. The ML layer only gets a vote when it has at least 30 walk-forward forecasts, beats the zero-return MAE, and reaches at least 50% directional accuracy. A configurable `StrategyEngine` threshold (default `0.004`, or 0.4% gross predicted return) filters tiny forecasts; it is not a transaction-cost estimate.

An event can affect this summary only when Gemini reports confidence of at least 0.65, severity of at least 4, a clear positive/negative direction, and a scope that matches the ticker or its market. A matching severe negative event can block a BUY and return HOLD; it does not force a SELL because the app does not know whether a user owns the stock. Positive news can support an existing BUY but cannot create one on its own. Conflicting technical and qualified ML directions produce HOLD. The Gemini analysis remains an uncalibrated text classification, not measured price impact.

This latest-bar summary is deliberately kept out of historical backtests and does not send orders. The backtest continues to use only information available along its historical signal series. The current event archive is too small and recent to train a reliable event-only return model. Training only on event dates would answer the conditional question “what happens on event days?” and would not replace the regular daily direction forecast. Keep event studies as a separate experiment until enough timestamped, source-backed events and resolved market outcomes have accumulated.

### Pooled versus per-ticker learning

To check whether stocks in the same market can teach a shared model useful patterns, run one market at a time:

```bash
python benchmark_panel.py --market bist
python benchmark_panel.py --market us
```

This keeps the target and features fixed and compares pooled ElasticNet, a separate ElasticNet per ticker, and zero-return predictions on shared calendar folds. At each fold cutoff, training rows are included only when their next-session target has already resolved. Parameter selection uses an earlier chronological slice of the training data. The output summary and date-level predictions are excluded from Git. Treat the result as an experiment; keep a later forward period untouched before calling a model better.

In the current exploratory run, pooled ElasticNet beat zero-return MAE on 2/29 eligible BIST tickers (median paired difference: +0.0168 percentage points, where positive is worse) and 16/28 eligible US tickers (−0.0013 percentage points, where negative is better). The US advantage is tiny and reversed in the last validation block; it is not evidence of a reliable trading edge. In the separate per-ticker comparison, zero-return remained best on 37/57 tickers, while ElasticNet was the strongest tested ML candidate but beat zero-return on only 15/57. These results support a cautious baseline fallback, not an unconditional model switch.

### Return target experiments

`Return_5d` is an input feature; it does not define a five-session forecast. Run each target explicitly:

```bash
python benchmark_models.py --horizon 1 --target-mode absolute --output model_targets_1d_absolute.csv --predictions-output model_targets_1d_absolute_oof.csv
python benchmark_models.py --horizon 5 --target-mode absolute --output model_targets_5d_absolute.csv --predictions-output model_targets_5d_absolute_oof.csv
python benchmark_models.py --horizon 1 --target-mode excess --output model_targets_1d_excess.csv --predictions-output model_targets_1d_excess_oof.csv
python benchmark_models.py --horizon 5 --target-mode excess --output model_targets_5d_excess.csv --predictions-output model_targets_5d_excess_oof.csv
```

`absolute` predicts the stock return. `excess` predicts stock return minus the same-period benchmark return (XU100 for BIST, SPY for US); a zero excess-return forecast means matching the benchmark, not a zero stock return. Five-session predictions are spaced five sessions apart and training rows are purged until their label end date is known at the forecast cutoff. Overlapping five-session outcome windows are therefore not counted as independent daily observations.

The latest 57-ticker run still did not find a broad ML win. Median MAE improvement over the horizon-matched zero baseline was ElasticNet −0.30% (1-session absolute), −1.27% (5-session absolute), −0.10% (1-session excess), and −0.56% (5-session excess). The zero baseline had the lowest per-ticker MAE on 37/57, 40/57, 29/57, and 35/57 names respectively. Negative improvement means the model had higher MAE. Interpret BIST and US separately; no result here establishes a trading edge.

### News event capture

The app's current Yahoo/RSS sources return recent headlines, not a five-year article archive. A one-time LLM classification cannot recreate historical headlines. To begin building a timestamped, source-backed forward archive, run:

```bash
python capture_news_events.py --tickers THYAO.IS ASELS.IS GARAN.IS AAPL NVDA TSLA --max-new 10
```

On Windows PowerShell, first change to the repository folder and use its virtual environment (or replace that Python path with your installed environment):

```powershell
Set-Location "C:\Users\Deniz Sena\algorithmic_trading_analysis"
python .\capture_news_events.py --tickers THYAO.IS ASELS.IS AAPL NVDA --max-new 3
```

The existing Gemini API classifies each new headline into open-vocabulary `event_type`, broad category, exposure scope (issuer/sector/country/global), direction, severity, and confidence. The collector stores publication time separately from first-seen/usable time, deduplicates articles, records which ticker feeds were checked, and caps each run to control free-tier use. `news_event_features.py` assigns news conservatively to the next trading session and builds scope, severity, direction, and hashed open-vocabulary event-type features. The benchmark can compare `price_only` with `price_plus_events` on the same feed-covered dates:

```bash
python benchmark_models.py --horizon 1 --target-mode absolute --news-events-csv news_events.csv --output model_targets_news_1d.csv --predictions-output model_targets_news_1d_oof.csv
```

A fresh or sparse archive is expected to produce too few validation rows; do not interpret it as a five-year news backtest. A verified historical archive is still needed for that.

### Up/down direction experiment

Return MAE and direction accuracy answer different questions. This price-only experiment evaluates whether the model classifies the next 1-session or 5-session stock move as up/down. It compares class-weighted Logistic Regression, Random Forest, and (when installed) XGBoost Classifier against both an always-up forecast and the majority direction observed in each fold's training history. Folds are chronological, 5-session test outcomes do not overlap, and training labels that extend past the test cutoff are purged.

On Windows PowerShell:

```powershell
Set-Location "C:\Users\Deniz Sena\algorithmic_trading_analysis"
python .\benchmark_direction.py --horizons 1 5
```

The first run downloads five years of OHLCV data into the ignored `price_cache/` folder; later runs reuse those same files for a fair model-to-model comparison. Pass `--refresh-prices` to download updated histories. The cache is local and is not committed to GitHub.

The first 252 sessions are the initial training window by default. After that, the model is refit at each forecast origin with all labels available up to that date and predicts only the next direction. For five-session forecasts, origins are spaced five trading sessions apart to avoid overlapping outcomes. The summary reports accuracy, balanced accuracy, up/down recall, and the share of up predictions. Balanced accuracy is the key direction metric when a model overpredicts one class.

The benchmark also reports `xgboost_adaptive_threshold` next to `xgboost_classifier`. The standard classifier uses a fixed 0.50 probability threshold. The adaptive version chooses among thresholds from 0.35 to 0.65 using up to the last 252 **earlier out-of-fold XGBoost predictions**, optimizing balanced accuracy; it waits for at least 120 prior predictions and otherwise uses 0.50. Because it only learns its threshold from forecasts whose outcomes were already observed, it does not tune on the current or future test outcome. This is a threshold experiment, not proof the underlying model is more predictive: compare balanced accuracy and both class recalls against the fixed-threshold model and baselines. The prediction CSV includes `Probability_Up` and `Decision_Threshold` so the decision can be inspected.

To evaluate whether classified news events add direction information, pass the local event archive. The script restricts both arms to the same ticker dates where a feed query or an observed headline provides coverage, then compares `price_only` against `price_plus_events` on identical forecast dates:

```powershell
python .\benchmark_direction.py --tickers THYAO.IS ASELS.IS GARAN.IS AAPL NVDA TSLA --horizons 1 5 --models xgboost_classifier --news-events-csv news_events.csv --cache-only --summary-output direction_news_summary.csv --predictions-output direction_news_oof.csv
```

The summary's `Feature_Set` column identifies the paired arms, and `Market` keeps BIST and US metrics separate. This command retrains XGBoost and compares it with the always-up and training-majority baselines; omit `--models` to run every classifier. `--cache-only` requires the OHLCV cache files already exist and avoids a network request. Capped RSS months mark only dates with an observed headline; successful uncapped query windows mark the requested dates. RSS coverage is best-effort, so this is an archive-conditional comparison, not evidence that every historical news item was found. Historical classifications also assume the publication timestamp was when the event interpretation was available; inspect `availability_basis` before treating it as a realistic live simulation. For sector events, optionally pass `--sector-map-json` with a JSON object mapping tickers to the sector names used by Gemini. Keep the ordinary price-only benchmark as the baseline.

For a stricter test of transfer to new stocks, run the pooled unseen-ticker benchmark:

```powershell
python .\benchmark_direction_panel.py --market all --horizons 1 5
```

This divides eligible tickers into five groups and tests each group only in later chronological blocks; all labels that would not yet be known at the forecast date are purged. Related share classes such as GOOG/GOOGL are kept in the same held-out group. The `--market bist` and `--market us` options run the same experiment separately by market. It compares a compact price/market feature set with longer trend, volatility-regime, and market-relative features. Calibrated XGBoost thresholds use up to three expanding chronological validation blocks inside each outer training fold. Each calibration fit excludes labels unresolved at its validation start, and each validation label must resolve by the next block or the outer test cutoff. Candidate decision and confidence thresholds are computed only from these past validation forecasts; the held-out tickers and outer test outcomes do not set them. For each extended model, selective variants target 10%, 20%, 30%, and 50% coverage by default. `*_selective_summary.csv` reports accuracy alongside actual coverage; low coverage means most dates receive no signal. Change the target coverage levels with `--target-coverages 0.1 0.2 0.3 0.5`. Treat 60–70% selective accuracy as useful only if it repeats across ticker groups and time blocks at acceptable coverage. The ordinary summary and the always-up/training-majority baselines remain the reference for all-date performance. Results are descriptive historical tests, not a guarantee of future accuracy.

An earlier December 2026 five-session run (29 eligible BIST tickers, 28 eligible US tickers) reported a BIST fixed-threshold XGBoost result of 53.59% accuracy / 53.58% balanced accuracy, versus the always-up baseline's 51.48% accuracy / 50.00% balanced accuracy. The US fixed-threshold XGBoost reached only 50.07% / 50.81%, below the 54.70% always-up accuracy. The selective US XGBoost reached 60.39% accuracy at 15.30% actual coverage for the 20% training target, but its accuracy varied from 43.3% to 81.8% across the five later time blocks. In BIST, the 10% target produced 73.68% accuracy on only 38 of 4,495 predictions (0.85% coverage), with 51.25% balanced accuracy; this is too sparse to claim a useful general model. Current evidence does not support a stable 60–70% forecast across dates and stocks.

Pooling BIST and US also did not solve the transfer problem: across 57 tickers and 8,978 held-out predictions, the XGBoost extended-feature model scored 50.86% accuracy / 52.46% balanced accuracy, while the always-up baseline scored 53.12% / 50.00%. The selective XGBoost at its 10% training coverage target scored 51.24% / 46.92% at 9.46% actual coverage. The generated summaries and time-block files are local benchmark outputs and are ignored by Git.

In a preceding BIST-only iteration, changing the extended XGBoost decision threshold from raw accuracy to balanced-accuracy selection improved its pooled result from 52.41% / 51.77% to 53.15% / 52.89% and reduced its up-prediction share from 71.88% to 58.69%. It still trailed that run's fixed-threshold base-feature model (53.59% / 53.58%) and the gain did not repeat in every time block, so it remains a benchmark candidate rather than an application default.

The current paired five-session BIST experiment also compares expanding-history XGBoost with trailing 252/504-session windows, a past-only nested window selector, a model trained on each ticker's own history, a bank-peer feature ablation, and an XGBoost regressor whose predicted return sign becomes the direction decision. Run the BIST-only comparison with:

```powershell
python .\benchmark_direction_panel.py --market bist --horizons 5 --summary-output direction_bist_h5_summary.csv --predictions-output direction_bist_h5_oof.csv --selective-summary-output direction_bist_h5_selective_summary.csv
```

In the latest paired run (29 eligible tickers and 4,495 held-out predictions), fixed base-feature XGBoost scored 53.24% accuracy / 53.21% balanced accuracy, against 51.48% / 50.00% for always-up. The trailing 504-session variant scored 53.62% / 53.70%, a small gain of 0.38 / 0.49 percentage points; its balanced accuracy across the five chronological blocks was 60.73%, 49.15%, 52.89%, 50.42%, and 52.31%, and it beat the base model on 18 of 29 tickers. Keep it as a research candidate because its gains are not consistent across time blocks. The trailing 252-session model scored 52.57% / 52.71%, while the nested selector scored 52.88% / 52.99%; neither beat the fixed 504-session model.

A separate paired ablation adds leave-one-ticker-out cross-sectional breadth: among the other observed names in the same market on each prediction date, it records the positive-return share, median return, and return IQR over 1 and 5 sessions. BIST and US names are grouped separately, at least five peers are required (otherwise the feature is neutral zero), and this assumes a post-close forecast because same-date closing returns are used. Run it with:

```powershell
python .\benchmark_direction_panel.py --market bist --horizons 5 --summary-output direction_bist_h5_breadth_summary.csv --predictions-output direction_bist_h5_breadth_oof.csv --selective-summary-output direction_bist_h5_breadth_selective_summary.csv
```

On the same 29 tickers and 4,495 held-out predictions, adding breadth to the extended XGBoost scored 52.10% / 52.31%, below the extended model without breadth (52.57% / 52.79%). It improved only 8 of 29 ticker accuracies and lost accuracy in four of five time blocks. Random Forest with breadth scored 52.53% / 52.91% versus 52.24% / 52.56% without breadth, but its paired accuracy improved on only 14 of 29 tickers and the time-block changes were mixed. Treat this as a negative XGBoost ablation and a weak, unstable Random Forest result; it does not replace the 504-session XGBoost candidate or the app default.

The per-ticker-history classifier scored 51.21% / 51.30%. Adding the bank-peer features scored 52.32% / 52.53% for XGBoost, so neither is a broad improvement. Past-only calibration of the base XGBoost threshold scored 51.37% / 51.02%, below the fixed-threshold base model, and its 10% selective target covered only 1.74% of predictions at 57.69% accuracy / 62.41% balanced accuracy. The XGBoost regressor-sign model scored 51.55% accuracy / 50.08% balanced accuracy and predicted up on 99.58% of rows. Its return MAE was 4.47 percentage points versus 4.41 for the zero-return forecast. Regression OOF fields `Predicted_Return` and `Actual_Next_Return` are raw return fractions; `Probability_Up` is blank for this model and `Decision_Threshold_Type` is `return_fraction`.

These repeated OOF results are development evidence, not an untouched final test. The experiments have not produced stable 70% direction accuracy; the app's default model has not been changed. A 70% claim should require enough selected-signal coverage and consistency across chronological blocks, then a frozen-model forward evaluation.

The code-only regression suite (no market download/API quota) can be run with:

```powershell
python -m unittest discover -v
```

Historical news capture now has two phases. First archive raw headlines without using Gemini:

```powershell
python .\capture_news_events.py --tickers AAPL NVDA --from-date 2025-01-01 --to-date 2025-02-01 --headlines-only --max-headlines 100 --output news_events.csv
```

Then classify already archived headlines, without querying the news feed again. The tool sends multiple headlines per Gemini request and checkpoints each successful batch:

```powershell
python .\capture_news_events.py --classify-pending --max-new 5000 --batch-size 50 --pause-seconds 0 --output news_events.csv
```

`--max-new` is the number of headlines to classify, `--batch-size` is the maximum headlines in one Gemini request, and `--pause-seconds` spaces requests when needed. If a request fails, that batch is marked retryable and later headlines remain pending; rerun the same command to resume.

If Gemini client startup fails with a Windows `SSLKEYLOGFILE` permission error, remove that variable only from the current PowerShell session before running the command: `Remove-Item Env:SSLKEYLOGFILE`. The API key remains loaded from `.env`.

For a resumable five-year backfill across the six default tickers, query one month at a time:

```powershell
python -u .\backfill_news_headlines.py --from-date 2021-12-27 --to-date 2026-12-27 --max-queries 366 --pause-seconds 1.5 --output news_events.csv
```

Completed ticker/month windows are skipped on rerun. Use `--max-queries` to bound one run and continue later with the same command. Each RSS query returns at most 20 results; `result_limit_reached` marks windows where that cap was hit. This is a larger best-effort title archive, not a complete five-year news database. Classify pending titles later in batches with the command above.

The end date is exclusive. A date-range query skips Yahoo Finance and uses a 10-second-bounded RSS request; the default recent-news mode still supports Yahoo with RSS fallback. `--headlines-only` saves pending raw titles without an LLM request. `--classify-pending` processes at most `--max-new` titles and checkpoints each batch; failed titles remain retryable. Direct capture still saves each headline before classification. Only successfully classified `row_type=event` rows become event features. Gemini requests use a 30-second timeout by default; override it with `LLM_REQUEST_TIMEOUT_MS`. Google News RSS date searches are best-effort and return at most 20 results per ticker query, so they are not a verified or complete five-year archive. Historical rows store `available_at=public_at` with `availability_basis=historical_publication_time_assumed`; this is an explicit backtest assumption, while `first_seen_at` remains the actual backfill time. Review source timestamps and coverage before using these rows in an ML evaluation.

## 🗞️ Event Intelligence: First Increment

`event_intelligence.py` establishes the event data contract. `category` is a broad grouping, while `event_type` is open text so new events are not restricted to a hard-coded list. Each record keeps event time separate from public time, and stores source, country, named entities, affected tickers/sectors, direction, severity, novelty, relevance, and classification confidence. Politician transaction records can additionally retain the reported asset, buy/sell/exchange side, transaction date, and public disclosure date.

`llm_event_analyzer.py` uses Gemini to extract a structured interpretation from one pasted headline/article at a time. The news tab offers a manual preview and can prefill the latest fetched headline. The response includes an open-vocabulary event type, broad category, entities, possible market channels, severity, confidence, evidence excerpts, and unknowns. This is only an AI-assisted text interpretation: it does not save an event, calculate its realized market impact, or generate a buy/sell signal.

For local setup, put the key in the ignored `.env` file (never commit the key):

```text
GEMINI_API_KEY=your_key_here
LLM_MODEL=gemini-3.5-flash-lite
LLM_REQUEST_TIMEOUT_MS=30000
```

Install the declared packages with `pip install -r requirements.txt`. Gemini's free tier has changing quotas, and Google's pricing page says free-tier prompts may be used to improve its products; use public news text only for this prototype.

The transparent `priority_score` (0–100) is only a **review queue score**:

```text
100 × (severity / 5) × source reliability × novelty × relevance × classification confidence
```

It is not a probability, expected return, or buy/sell signal. The system must measure realized market response separately with an event study: the asset's return minus a suitable market benchmark over a stated number of trading sessions. For example, a Turkish political event can be evaluated against BIST 100 (`XU100.IS`), while a US event can be compared with a broad US benchmark, with concurrent market drivers recorded as context.

The public timestamp is the usable timestamp for backtests. Public politician disclosures are delayed records, not a complete real-time portfolio feed. The U.S. Senate's disclosure rules allow a Periodic Transaction Report (PTR) to be filed up to 45 days after a transaction, and the report may become publicly available later; a politician's reported transaction therefore cannot be treated as information investors knew on the trade date. [Senate financial-disclosure rules](https://www.ethics.senate.gov/ethicsrules/financialdisclosure/). For Turkish listed-company disclosures, KAP states that material/special circumstances are disclosed when they arise or become known. [KAP general information](https://www.kap.org.tr/tr/about/genel-bilgi).

The 1-session/5-session and absolute/excess target matrix has been run on 57 eligible tickers; it did not show a broad ML improvement over the matching zero baseline. The next experiment is the same-date price-only versus event-feature ablation using a verified historical archive or sufficient daily forward collection, followed by an untouched paper-prediction period. Current project code calls Gemini's API directly for event extraction; it does not yet call a separate MCP news server. Event occurrence, public availability, and measured benchmark-adjusted response remain separate fields; LLM severity/direction are candidate inputs, never ground-truth market impact.

---

## 🗺️ Development Roadmap

- [x] **Step 1: Web Interface & Dashboard (Streamlit):** Multi-layered fintech UI, dynamic Plotly charts, customizable risk parameters, and SPK-compliant disclaimer. *(Completed)*
- [x] **Step 2: Advanced ML Engine (XGBoost):** Conservative gradient-boosted trees, chronological parameter selection and walk-forward metrics, Ridge fallback, and model-specific feature importance. Small data sets continue with Ridge.
- [ ] **Step 3: Neural Sentiment & RAG (LLM):** Replace lexicon-based VADER scoring with a local vector database and Large Language Model (RAG) assessing nuanced geopolitical and market impact.
- [ ] **Step 4: Cloud Deployment & Alerts:** One-click deployment to Streamlit Community Cloud / Railway and instant signal delivery via Telegram webhook bots.

---

## ⚖️ Legal & Regulatory Disclaimer

> **IMPORTANT NOTICE:** This software and web terminal are developed **strictly for educational, academic research, and simulation purposes**.
>
> Under no circumstances should the signals, indicators, model weights, or predictions generated by this platform be construed as financial advice, investment recommendations, or portfolio management. Trading financial instruments carries substantial risk of capital loss.

---

## 👨‍💻 Author & Contributions

Created by **Deniz Sena**.  
Feel free to open an [Issue](https://github.com/Denizsenac/algorithmic_trading_analysis/issues) or submit a Pull Request to contribute!
