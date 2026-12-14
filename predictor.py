import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # Ridge remains available in minimal/offline environments.
    XGBRegressor = None


LOG_FILE = "predictions_log.json"


class PricePredictor:
    """Next-session return model with chronological validation and safe fallback."""

    def __init__(
        self, df, model_type="auto", horizon=1, target_mode="absolute",
        sample_mask_column=None,
    ):
        if horizon not in (1, 5):
            raise ValueError("horizon şu an 1 veya 5 seans olabilir")
        if target_mode not in {"absolute", "excess"}:
            raise ValueError("target_mode 'absolute' veya 'excess' olmalıdır")
        self.df = df.copy()
        self.requested_model = model_type
        self.horizon = horizon
        self.target_mode = target_mode
        self.sample_mask_column = sample_mask_column
        self.model_type = None
        self.model = None
        self.features = [
            "Return_1d", "Return_5d", "SMA_20_Dist", "RSI_14",
            "Sentiment_Score", "Vol_20d", "Vol_Ratio",
        ]
        self.features.extend(
            feature for feature in ("Market_Return_1d", "Market_Return_5d")
            if feature in self.df.columns
        )
        self.features.extend(
            feature for feature in self.df.columns
            if feature.startswith("Event_") and feature not in self.features
        )
        self.feature_importance = {}
        self.validation_metrics = {}
        self.validation_predictions = []
        self.best_params = {}

    def _prepare_features(self):
        self.df["_Source_Position"] = np.arange(len(self.df))
        if "Return_1d" not in self.df:
            self.df["Return_1d"] = self.df["Close"].pct_change(1)
        if "Return_5d" not in self.df:
            self.df["Return_5d"] = self.df["Close"].pct_change(5)
        if "SMA_20" not in self.df:
            self.df["SMA_20"] = self.df["Close"].rolling(20).mean()
        if "SMA_20_Dist" not in self.df:
            self.df["SMA_20_Dist"] = (self.df["Close"] - self.df["SMA_20"]) / self.df["SMA_20"]
        if "RSI_14" not in self.df:
            delta = self.df["Close"].diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
            rs = gain / loss.replace(0, np.nan)
            self.df["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
        if "Sentiment_Score" not in self.df:
            self.df["Sentiment_Score"] = 0.0
        if "Vol_20d" not in self.df:
            self.df["Vol_20d"] = self.df["Return_1d"].rolling(20).std()
        if "Vol_Ratio" not in self.df:
            if "Volume" in self.df:
                mean_vol = self.df["Volume"].rolling(20).mean().replace(0, np.nan)
                self.df["Vol_Ratio"] = self.df["Volume"] / mean_vol
            else:
                self.df["Vol_Ratio"] = 1.0

        # Inputs are known at t; label ends at the requested future session.
        future_close = self.df["Close"].shift(-self.horizon)
        stock_return = future_close / self.df["Close"] - 1.0
        if self.target_mode == "excess":
            if "Benchmark_Close" not in self.df.columns:
                raise ValueError("Excess getiri hedefi için Benchmark_Close verisi gerekli")
            future_benchmark = self.df["Benchmark_Close"].shift(-self.horizon)
            benchmark_return = future_benchmark / self.df["Benchmark_Close"] - 1.0
            self.df["Target_Next_Return"] = stock_return - benchmark_return
        else:
            self.df["Target_Next_Return"] = stock_return
        self.df["Target_Next_Date"] = pd.Series(self.df.index, index=self.df.index).shift(
            -self.horizon
        )

    @staticmethod
    def _make_xgb(params=None):
        settings = {
            "max_depth": 2,
            "learning_rate": 0.025,
            "n_estimators": 250,
        }
        if params:
            settings.update(params)
        return XGBRegressor(
            objective="reg:squarederror", **settings,
            min_child_weight=8, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5.0,
            random_state=42, n_jobs=1, verbosity=0,
        )

    def _new_model(self, use_xgb, params=None, scaled_ridge=False, use_elasticnet=False):
        if use_xgb:
            return self._make_xgb(params)
        if scaled_ridge:
            alpha = params.get("alpha", 1.0) if params else 1.0
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        if use_elasticnet:
            settings = {"alpha": 0.01, "l1_ratio": 0.5}
            if params:
                settings.update(params)
            return make_pipeline(
                StandardScaler(),
                ElasticNet(**settings, max_iter=10000, tol=1e-4, random_state=42),
            )
        return Ridge(alpha=1.0)

    def _tune_xgb(self, data):
        """Choose a small parameter set on a chronological tail of training data."""
        default = {"max_depth": 2, "learning_rate": 0.025, "n_estimators": 250}
        if len(data) < 80:
            return default
        split = max(50, int(len(data) * 0.8))
        if len(data) - split < 15:
            return default
        candidates = [
            default,
            {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 150},
            {"max_depth": 3, "learning_rate": 0.025, "n_estimators": 150},
        ]
        split_date = data.index[split]
        train = data.iloc[:split]
        train = train[train["Target_Next_Date"] <= split_date]
        train_x = train[self.features]
        train_y = train["Target_Next_Return"]
        valid_x = data.iloc[split:][self.features]
        valid_y = data.iloc[split:]["Target_Next_Return"]
        scores = []
        for params in candidates:
            candidate = self._new_model(True, params)
            candidate.fit(train_x, train_y)
            prediction = candidate.predict(valid_x)
            scores.append(mean_absolute_error(valid_y, prediction))
        return candidates[int(np.argmin(scores))].copy()

    def _tune_elasticnet(self, data):
        """Select regularization on a chronological tail inside the training fold."""
        default = {"alpha": 0.01, "l1_ratio": 0.5}
        if len(data) < 80:
            return default
        split = max(50, int(len(data) * 0.8))
        if len(data) - split < 15:
            return default
        candidates = [
            {"alpha": 0.001, "l1_ratio": 0.25},
            {"alpha": 0.005, "l1_ratio": 0.25},
            {"alpha": 0.01, "l1_ratio": 0.25},
            {"alpha": 0.005, "l1_ratio": 0.75},
            {"alpha": 0.01, "l1_ratio": 0.75},
            {"alpha": 0.05, "l1_ratio": 0.75},
        ]
        split_date = data.index[split]
        train = data.iloc[:split]
        train = train[train["Target_Next_Date"] <= split_date]
        train_x = train[self.features]
        train_y = train["Target_Next_Return"]
        valid_x = data.iloc[split:][self.features]
        valid_y = data.iloc[split:]["Target_Next_Return"]
        scores = []
        for params in candidates:
            candidate = self._new_model(False, params, use_elasticnet=True)
            candidate.fit(train_x, train_y)
            prediction = candidate.predict(valid_x)
            scores.append(mean_absolute_error(valid_y, prediction))
        return candidates[int(np.argmin(scores))].copy()

    def _walk_forward_validate(
        self, data, use_xgb, scaled_ridge=False, use_elasticnet=False
    ):
        """Evaluate expanding chronological folds; never shuffle market observations."""
        n = len(data)
        if n < 50:
            return
        first_test = max(40, int(n * 0.65))
        average_fold = int(np.ceil((n - first_test) / 5))
        test_size = max(self.horizon, int(np.ceil(average_fold / self.horizon) * self.horizon))
        predictions, actuals = [], []
        prediction_rows = []
        fold = 0
        last_test_source_position = None
        for start in range(first_test, n, test_size):
            end = min(start + test_size, n)
            if start < 30 or end <= start:
                continue
            fold += 1
            validation_start = data.index[start]
            train_data = data.iloc[:start]
            train_data = train_data[train_data["Target_Next_Date"] <= validation_start]
            if use_xgb:
                params = self._tune_xgb(train_data)
            elif use_elasticnet:
                params = self._tune_elasticnet(train_data)
            else:
                params = None
            model = self._new_model(
                use_xgb, params, scaled_ridge=scaled_ridge,
                use_elasticnet=use_elasticnet,
            )
            model.fit(train_data[self.features], train_data["Target_Next_Return"])
            test_positions = []
            for position in range(start, end):
                source_position = int(data.iloc[position]["_Source_Position"])
                if (
                    last_test_source_position is None
                    or source_position - last_test_source_position >= self.horizon
                ):
                    test_positions.append(position)
                    last_test_source_position = source_position
            if not test_positions:
                continue
            test_data = data.iloc[list(test_positions)]
            fold_predictions = model.predict(test_data[self.features]).tolist()
            fold_actuals = test_data["Target_Next_Return"].tolist()
            predictions.extend(fold_predictions)
            actuals.extend(fold_actuals)
            for position, actual, prediction in zip(
                test_positions, fold_actuals, fold_predictions
            ):
                row = data.iloc[position]
                prediction_rows.append({
                    "Prediction_Date": data.index[position],
                    "Target_Date": row["Target_Next_Date"],
                    "Fold": fold,
                    "Actual_Return": float(actual),
                    "Predicted_Return": float(prediction),
                })
        if not actuals:
            return
        self.validation_predictions = prediction_rows
        self.validation_metrics = {
            "samples": len(actuals),
            "mae": float(mean_absolute_error(actuals, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(actuals, predictions))),
            "directional_accuracy": float(np.mean(np.sign(actuals) == np.sign(predictions))),
            "zero_return_mae": float(mean_absolute_error(actuals, np.zeros(len(actuals)))),
            "zero_return_rmse": float(np.sqrt(mean_squared_error(actuals, np.zeros(len(actuals))))),
            "method": "expanding walk-forward",
        }

    def _train_auto(self, last_price, target_date):
        """Use a model only when chronological validation clears a conservative bar."""
        candidates = ["ridge", "ridge_scaled", "elasticnet"]
        training_data = self.df.dropna(
            subset=["Target_Next_Return"] + self.features
        )
        if XGBRegressor is not None and len(training_data) >= 60:
            candidates.append("xgboost")

        evaluated = []
        for name in candidates:
            candidate = PricePredictor(
                self.df, model_type=name, horizon=self.horizon,
                target_mode=self.target_mode,
                sample_mask_column=self.sample_mask_column,
            )
            forecast, _ = candidate.train_and_predict()
            if candidate.validation_metrics and candidate.validation_predictions:
                evaluated.append((name, candidate, forecast))

        if not evaluated:
            self.model_type = "Zero-Return Baseline"
            self.selection_note = "Yeterli walk-forward doğrulama yok; nötr tahmin kullanıldı."
            return last_price, target_date

        reference = evaluated[0][1].validation_metrics
        baseline_mae = reference["zero_return_mae"]
        baseline_rmse = reference["zero_return_rmse"]
        accepted = []
        for name, candidate, forecast in evaluated:
            metrics = candidate.validation_metrics
            rows = candidate.validation_predictions
            folds = sorted({row["Fold"] for row in rows})
            winning_folds = 0
            for fold in folds:
                fold_rows = [row for row in rows if row["Fold"] == fold]
                fold_actuals = np.array([row["Actual_Return"] for row in fold_rows])
                fold_predictions = np.array([row["Predicted_Return"] for row in fold_rows])
                model_mae = mean_absolute_error(fold_actuals, fold_predictions)
                zero_mae = mean_absolute_error(fold_actuals, np.zeros(len(fold_actuals)))
                winning_folds += model_mae < zero_mae

            relative_improvement = (
                (baseline_mae - metrics["mae"]) / baseline_mae
                if baseline_mae else 0.0
            )
            required_wins = int(np.ceil(len(folds) * 0.6))
            if (
                relative_improvement >= 0.01
                and len(folds) >= 3
                and winning_folds >= required_wins
            ):
                accepted.append((metrics["mae"], name, candidate, forecast))

        if accepted:
            _, selected_name, selected, forecast = min(accepted, key=lambda item: item[0])
            self.__dict__.update(selected.__dict__)
            self.requested_model = "auto"
            self.selected_model = selected_name
            self.selection_note = (
                "Model, walk-forward doğrulama bloklarının en az %60'ında "
                "sıfır-getiri referansını geçti ve toplam MAE'yi en az %1 düşürdü. "
                "Bu doğrulama seçimde kullanıldığı için bağımsız test sonucu değildir."
            )
            return forecast, target_date

        self.validation_metrics = {
            "samples": reference["samples"],
            "mae": baseline_mae,
            "rmse": baseline_rmse,
            "directional_accuracy": None,
            "zero_return_mae": baseline_mae,
            "zero_return_rmse": baseline_rmse,
            "method": reference["method"],
        }
        self.validation_predictions = [
            {**row, "Predicted_Return": 0.0}
            for row in evaluated[0][1].validation_predictions
        ]
        self.model_type = "Zero-Return Baseline"
        self.selected_model = "zero_return"
        self.model = None
        self.best_params = {}
        self.feature_importance = {}
        self.selection_note = (
            "Hiçbir ML adayı, sıfır-getiri tahminini en az %1 MAE farkıyla "
            "ve doğrulama bloklarının en az %60'ında geçemedi; nötr tahmin kullanıldı. "
            "Bu doğrulama seçimde kullanıldığı için bağımsız test sonucu değildir."
        )
        return last_price, target_date

    def train_and_predict(self):
        """Return (predicted next-session close, target date)."""
        self._prepare_features()
        training_data = self.df.dropna(subset=["Target_Next_Return"] + self.features).copy()
        if self.sample_mask_column:
            if self.sample_mask_column not in self.df.columns:
                raise ValueError(
                    f"Örnek kapsam sütunu bulunamadı: {self.sample_mask_column}"
                )
            training_data = training_data.loc[
                pd.to_numeric(
                    self.df.loc[training_data.index, self.sample_mask_column],
                    errors="coerce",
                ).fillna(0) > 0
            ]
        last_price = float(self.df.iloc[-1]["Close"])
        target_date = (self.df.index[-1] + BDay(self.horizon)).normalize()
        if len(training_data) < 15:
            self.model_type = "insufficient_data"
            return last_price, target_date

        # Sparse news scores are excluded instead of letting a tree split on mostly zeros.
        if int((training_data["Sentiment_Score"] != 0.0).sum()) < 5:
            self.features.remove("Sentiment_Score")

        requested_model = str(self.requested_model).lower()
        if requested_model == "auto":
            return self._train_auto(last_price, target_date)

        scaled_ridge = requested_model == "ridge_scaled"
        use_elasticnet = requested_model == "elasticnet"
        use_xgb = (
            XGBRegressor is not None and len(training_data) >= 60
            and requested_model not in {"ridge", "ridge_scaled", "elasticnet"}
        )
        if requested_model == "ridge":
            use_xgb = False
        elif requested_model == "ridge_scaled":
            use_xgb = False
        elif requested_model == "elasticnet":
            use_xgb = False
        elif requested_model == "xgboost" and XGBRegressor is None:
            print("XGBoost is unavailable; falling back to Ridge.")
        elif requested_model == "xgboost" and len(training_data) < 60:
            print("Not enough observations for XGBoost; falling back to Ridge.")

        self.model_type = (
            "XGBoost" if use_xgb else "ElasticNet" if use_elasticnet else
            "Ridge (scaled)" if scaled_ridge else "Ridge"
        )
        self._walk_forward_validate(
            training_data, use_xgb, scaled_ridge=scaled_ridge,
            use_elasticnet=use_elasticnet,
        )
        if use_xgb:
            self.best_params = self._tune_xgb(training_data)
        elif use_elasticnet:
            self.best_params = self._tune_elasticnet(training_data)
        else:
            self.best_params = {}
        self.model = self._new_model(
            use_xgb, self.best_params, scaled_ridge=scaled_ridge,
            use_elasticnet=use_elasticnet,
        )
        self.model.fit(training_data[self.features], training_data["Target_Next_Return"])

        if use_xgb:
            self.feature_importance = dict(zip(self.features, self.model.feature_importances_))
        elif scaled_ridge:
            self.feature_importance = dict(zip(
                self.features, self.model.named_steps["ridge"].coef_
            ))
        elif use_elasticnet:
            self.feature_importance = dict(zip(
                self.features, self.model.named_steps["elasticnet"].coef_
            ))
        else:
            self.feature_importance = dict(zip(self.features, self.model.coef_))

        latest = self.df.iloc[[-1]][self.features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        predicted_return = float(self.model.predict(latest)[0])
        self.predicted_target_return = predicted_return
        # Avoid extreme one-day forecasts from small or noisy historical samples.
        predicted_return = float(np.clip(predicted_return, -0.15, 0.15))
        predicted_price = (
            last_price * (1.0 + predicted_return)
            if self.target_mode == "absolute" else last_price
        )
        return predicted_price, target_date

    @staticmethod
    def _load_log():
        if not os.path.exists(LOG_FILE):
            return []
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            backup = LOG_FILE + ".bak"
            os.replace(LOG_FILE, backup)
            print(f"Uyarı: {LOG_FILE} bozuktu, yedeği {backup} olarak saklandı.")
            return []
        except OSError as e:
            print(f"Uyarı: {LOG_FILE} okunamadı: {e}")
            return []
        return data if isinstance(data, list) else []

    def save_prediction(self, ticker, predicted_price, target_date_str,
                        actual_price_today, prediction_date_str=None):
        log_entry = {
            "Ticker": ticker,
            "Prediction_Date": prediction_date_str or datetime.today().strftime("%Y-%m-%d"),
            "Target_Date": target_date_str,
            "Predicted_Close": float(predicted_price),
            "Actual_Close_Today": float(actual_price_today),
        }
        entries = {}
        for log in self._load_log():
            if isinstance(log, dict):
                entries[(log.get("Ticker"), log.get("Target_Date"))] = log
        entries[(ticker, target_date_str)] = log_entry
        tmp_file = LOG_FILE + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(list(entries.values()), f, indent=4)
        os.replace(tmp_file, LOG_FILE)
        print(f"[{ticker}] Prediction saved to {LOG_FILE}")

    def evaluate_past_predictions(self, ticker, price_df, max_show=5):
        print(f"\n--- GEÇMİŞ TAHMİN KONTROLÜ ({ticker}) ---")
        closes = price_df["Close"]
        last_date = closes.index[-1]
        results, pending = [], 0
        for log in self._load_log():
            if not isinstance(log, dict) or log.get("Ticker") != ticker:
                continue
            try:
                target = pd.Timestamp(log.get("Target_Date"))
            except (ValueError, TypeError):
                continue
            if pd.isna(target):
                continue
            if target > last_date:
                pending += 1
            elif target in closes.index:
                results.append((target, float(log["Predicted_Close"]),
                                float(closes.loc[target]),
                                float(log.get("Actual_Close_Today", closes.loc[target]))))
        if not results:
            msg = f"[{ticker}] için karşılaştırılabilecek geçmiş tahmin yok."
            if pending:
                msg += f" ({pending} tahmin hedef günü bekliyor)"
            print(msg)
            return
        results.sort(key=lambda r: r[0])
        errors, correct_directions = [], 0
        for target, predicted, actual, ref_today in results[-max_show:]:
            error = abs(predicted - actual) / actual * 100.0
            errors.append(error)
            correct = (predicted >= ref_today) == (actual >= ref_today)
            correct_directions += int(correct)
            print(f"{target:%Y-%m-%d}: tahmin={predicted:.2f}, gerçek={actual:.2f}, "
                  f"sapma=%{error:.2f}, yön={'doğru' if correct else 'yanlış'}")
        print(f"Ortalama fiyat sapması ({len(errors)} tahmin): %{np.mean(errors):.2f}")
        print(f"Yön isabet oranı: %{correct_directions / len(errors) * 100.0:.1f}")
        if pending:
            print(f"({pending} tahmin hedef günü bekliyor)")
