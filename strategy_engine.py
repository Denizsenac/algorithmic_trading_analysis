import pandas as pd
import numpy as np


class StrategyEngine:
    def __init__(
        self, df, *, ticker=None, predicted_return=None, model_active=False,
        latest_event=None, min_expected_return=0.004,
    ):
        self.df = df.copy()  # Orijinal veriyi bozmamak için kopyasını alıyoruz
        self.ticker = str(ticker or "").upper()
        self.predicted_return = predicted_return
        self.model_active = bool(model_active)
        self.latest_event = latest_event if isinstance(latest_event, dict) else {}
        self.min_expected_return = max(float(min_expected_return), 0.0)

    def generate_signals(self):
        print("Generating hybrid trading signals (Technical + Sentiment)...\n")
        
        # Sinyalleri tutacak sütun: 0: Bekle (HOLD), 1: Al (BUY), -1: Sat (SELL)
        self.df['Signal'] = 0
        
        # 1. Testere Piyasasını Önleyen Çift Teyitli Trend Analizi:
        # Tek bir günlük fiyat gürültüsü yerine EMA_9 ve EMA_21 kesişimi + SMA_20 birlikte bakılır
        ema_9 = self.df.get('EMA_9', self.df['Close'])
        ema_21 = self.df.get('EMA_21', self.df['SMA_20'])
        
        uptrend = (self.df['Close'] > self.df['SMA_20']) & (ema_9 >= ema_21)
        downtrend = (self.df['Close'] < self.df['SMA_20']) & (ema_9 <= ema_21)

        # 2. Momentum Filtreleri:
        healthy_momentum = (self.df['RSI_14'] >= 42) & (self.df['RSI_14'] <= 72)
        oversold_bounce = self.df['RSI_14'] < 32
        overbought_exhaustion = self.df['RSI_14'] > 78

        # Teknik Alım ve Satım:
        tech_buy = (uptrend & healthy_momentum) | oversold_bounce
        tech_sell = downtrend | overbought_exhaustion

        # 3. Duygu (Sentiment) Katmanı:
        # Haber varsa pozitif duygu alımı destekler, negatif duygu kesin satış üretir ve alımı kilitler.
        sentiment = self.df.get('Sentiment_Score', pd.Series(0.0, index=self.df.index)).fillna(0.0)
        sentiment_positive = sentiment > 0.05
        sentiment_negative = sentiment < -0.05

        # Nihai Hibrit Karar:
        buy_condition = (tech_buy | sentiment_positive) & (~sentiment_negative)
        sell_condition = tech_sell | sentiment_negative

        self.df.loc[buy_condition, 'Signal'] = 1
        self.df.loc[sell_condition, 'Signal'] = -1
        
        # Alım-satım noktalarını okunaklı metinlere çeviriyoruz
        self.df['Action'] = self.df['Signal'].map({1: 'BUY', -1: 'SELL', 0: 'HOLD'})
        
        return self.df

    @staticmethod
    def _ticker_key(value):
        return "".join(ch for ch in str(value).upper() if ch.isalnum())

    def _event_applies_to_ticker(self):
        """Fail closed: only use events with strong classification and matching scope."""
        event = self.latest_event
        if not event.get("event_detected", False):
            return False, "Uygulanabilir olay analizi yok."
        try:
            confidence = float(event.get("classification_confidence", 0.0))
            severity = int(event.get("severity", 0))
        except (TypeError, ValueError):
            return False, "Olay güven/şiddet alanı geçersiz."
        direction = str(event.get("direction", "unclear")).lower()
        scope = str(event.get("impact_scope", "unclear")).lower()
        if confidence < 0.65 or severity < 4 or direction not in {"positive", "negative"}:
            return False, "Olay düşük güvenli, düşük şiddetli veya yönü belirsiz; etkisi nötr bırakıldı."

        ticker_key = self._ticker_key(self.ticker)
        affected = {
            self._ticker_key(value)
            for value in event.get("affected_tickers", [])
            if value
        }
        # Yahoo symbols may include the .IS suffix while an event extractor may not.
        ticker_aliases = {ticker_key}
        if ticker_key.endswith("IS"):
            ticker_aliases.add(ticker_key[:-2])
        if affected.intersection(ticker_aliases):
            return True, f"Olay {scope} kapsamıyla {self.ticker} için eşleşti."

        if scope == "global":
            return True, "Yüksek güvenli global olay eşleşti."
        if scope == "country":
            countries = {str(value).strip().casefold() for value in event.get("countries", [])}
            market_country = "turkey" if self.ticker.endswith(".IS") else "united states"
            aliases = {
                "turkey": {"turkey", "türkiye", "turkiye"},
                "united states": {"united states", "united states of america", "usa", "us"},
            }
            if countries.intersection(aliases[market_country]):
                return True, f"Yüksek güvenli ülke olayı {market_country} piyasasıyla eşleşti."
        return False, "Olayın kapsamı/sembol eşleşmesi doğrulanamadı; etkisi nötr bırakıldı."

    def evaluate_latest_decision(self):
        """Return an advisory latest-bar decision; never rewrite historical backtest signals."""
        if self.df.empty:
            return {"action": "HOLD", "reason": "Karar için fiyat verisi yok.", "event_applies": False}

        base_signal = int(self.df["Signal"].iloc[-1]) if "Signal" in self.df else 0
        ml_vote = 0
        if self.model_active and self.predicted_return is not None:
            try:
                forecast = float(self.predicted_return)
                if forecast >= self.min_expected_return:
                    ml_vote = 1
                elif forecast <= -self.min_expected_return:
                    ml_vote = -1
            except (TypeError, ValueError):
                forecast = None
        else:
            forecast = None

        event_applies, event_reason = self._event_applies_to_ticker()
        event_direction = str(self.latest_event.get("direction", "unclear")).lower()
        event_negative = event_applies and event_direction == "negative"
        event_positive = event_applies and event_direction == "positive"

        if event_negative and (base_signal == 1 or ml_vote == 1):
            final_signal = 0
            reason = "Yüksek güvenli negatif olay alım yönündeki sinyali veto etti; pozisyon bilgisi olmadan SELL üretilmedi."
        elif base_signal and ml_vote and base_signal != ml_vote:
            final_signal = 0
            reason = "Teknik/sentiment sinyali ile doğrulama eşiğini geçen ML tahmini çelişiyor; HOLD."
        elif base_signal:
            final_signal = base_signal
            reason = "Teknik ve sentiment katmanının son-bar sinyali korundu."
            if event_positive and base_signal == 1:
                reason += " Eşleşen pozitif olay bunu destekliyor; tek başına sinyal üretmedi."
        elif ml_vote:
            final_signal = ml_vote
            reason = "Doğrulama eşiğini geçen ML tahmini, teknik sinyal yokken yön adayı oluşturdu."
        else:
            final_signal = 0
            reason = "Aktif bir yön sinyali veya eşiği geçen ML tahmini yok; HOLD."

        action = {1: "BUY", -1: "SELL", 0: "HOLD"}[final_signal]
        return {
            "action": action,
            "reason": reason,
            "technical_action": {1: "BUY", -1: "SELL", 0: "HOLD"}[base_signal],
            "ml_action": {1: "BUY", -1: "SELL", 0: "HOLD"}[ml_vote],
            "ml_active": self.model_active,
            "predicted_return": forecast,
            "event_applies": event_applies,
            "event_reason": event_reason,
        }

