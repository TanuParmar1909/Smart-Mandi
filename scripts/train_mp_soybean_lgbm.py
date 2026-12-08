"""
Train and chronologically evaluate LightGBM forecasting & quantile risk models
on genuine historical Madhya Pradesh Soyabean mandi price records
(2015-01-01 to 2026-04-20, extracted from AGMARKNET/HuggingFace).

Train set: 2015-01-01 to 2024-12-31
Test set : 2025-01-01 to 2026-04-20 (strict chronological holdout)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "mp_soyabean_historical_2001_2026.parquet"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "mp_soybean_lgbm.joblib"
METRICS_PATH = MODELS_DIR / "mp_soybean_metrics.json"

FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "lag_7",
    "lag_14",
    "ma_3",
    "ma_7",
    "ma_14",
    "std_7",
    "std_14",
    "pct_change_1",
    "pct_change_7",
    "ratio_ma7",
    "ratio_ma14",
    "days_since_last",
    "month",
    "dayofweek",
    "dayofyear",
]


def canonicalize_market(name: str) -> str:
    cleaned = re.sub(r"\s+APMC$", "", str(name).strip(), flags=re.IGNORECASE).strip()
    if cleaned.lower() == "nalkehda":
        return "Nalkheda"
    return cleaned


def prepare_daily_series(df: pd.DataFrame, start_date: str = "2015-01-01") -> tuple[pd.DataFrame, dict]:
    work = df.copy()
    work["Arrival_Date"] = pd.to_datetime(work["Arrival_Date"])
    work = work[work["Arrival_Date"] >= pd.Timestamp(start_date)].copy()
    work["Market_Clean"] = work["Market"].map(canonicalize_market)

    # Filter extreme corrupted entries (< 1000 Rs/qtl in 2015+ Soyabean regime)
    before_outlier = len(work)
    work = work[(work["Modal_Price"] >= 1000.0) & (work["Modal_Price"] <= 15000.0)].copy()
    outliers_removed = before_outlier - len(work)

    daily = (
        work.groupby(["Market_Clean", "Arrival_Date"], as_index=False)
        .agg(
            Modal_Price=("Modal_Price", "median"),
            Min_Price=("Min_Price", "median"),
            Max_Price=("Max_Price", "median"),
            District=("District", "first"),
        )
        .sort_values(["Market_Clean", "Arrival_Date"])
        .reset_index(drop=True)
    )

    stats = {
        "rows_after_2015_filter": before_outlier,
        "outliers_removed": outliers_removed,
        "daily_market_rows": len(daily),
        "canonical_markets": int(daily["Market_Clean"].nunique()),
        "unique_dates": int(daily["Arrival_Date"].nunique()),
        "min_date": daily["Arrival_Date"].min().date().isoformat(),
        "max_date": daily["Arrival_Date"].max().date().isoformat(),
    }
    return daily, stats


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.sort_values(["Market_Clean", "Arrival_Date"]).copy()
    g = df.groupby("Market_Clean")["Modal_Price"]

    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_3"] = g.shift(3)
    df["lag_5"] = g.shift(5)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)

    df["ma_3"] = g.shift(1).rolling(3).mean().reset_index(level=0, drop=True)
    df["ma_7"] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    df["ma_14"] = g.shift(1).rolling(14).mean().reset_index(level=0, drop=True)
    df["std_7"] = g.shift(1).rolling(7).std().fillna(0.0).reset_index(level=0, drop=True)
    df["std_14"] = g.shift(1).rolling(14).std().fillna(0.0).reset_index(level=0, drop=True)

    df["pct_change_1"] = (df["lag_1"] - df["lag_2"]) / df["lag_2"]
    df["pct_change_7"] = (df["lag_1"] - df["lag_7"]) / df["lag_7"]
    df["ratio_ma7"] = df["lag_1"] / df["ma_7"]
    df["ratio_ma14"] = df["lag_1"] / df["ma_14"]

    df["days_since_last"] = (
        df.groupby("Market_Clean")["Arrival_Date"].diff().dt.days.clip(lower=1, upper=30)
    )
    df["month"] = df["Arrival_Date"].dt.month
    df["dayofweek"] = df["Arrival_Date"].dt.dayofweek
    df["dayofyear"] = df["Arrival_Date"].dt.dayofyear

    # Target: next-day log return relative to lag_1 (scale-invariant)
    df["target_log_ret"] = np.log(df["Modal_Price"] / df["lag_1"])

    feat_df = df.dropna(subset=FEATURE_COLS + ["target_log_ret"]).copy()
    # Clip extreme single-day log-return training spikes (e.g. > +-35% in 1 day)
    feat_df = feat_df[feat_df["target_log_ret"].abs() <= 0.35].reset_index(drop=True)
    return feat_df


def evaluate_multistep_7day(
    daily_test: pd.DataFrame,
    point_model: lgb.LGBMRegressor,
    max_origins: int = 250,
) -> dict:
    """Evaluate recursive 7-step forecasting on top test markets with continuous sequences."""
    top_markets = (
        daily_test.groupby("Market_Clean").size().sort_values(ascending=False).head(20).index.tolist()
    )
    actuals, preds_lgb, preds_naive = [], [], []
    origins_checked = 0

    for mkt in top_markets:
        mdf = daily_test[daily_test["Market_Clean"] == mkt].sort_values("Arrival_Date").reset_index(drop=True)
        if len(mdf) < 30:
            continue
        # Sample origins spaced every 10 trading days
        for idx in range(15, len(mdf) - 7, 10):
            if origins_checked >= max_origins:
                break
            history_prices = mdf["Modal_Price"].iloc[:idx].tolist()
            anchor_date = mdf["Arrival_Date"].iloc[idx - 1]
            anchor_price = history_prices[-1]
            cur_prices = list(history_prices)
            cur_date = anchor_date

            for step in range(1, 8):
                next_date = mdf["Arrival_Date"].iloc[idx - 1 + step]
                gap_days = min(max((next_date - cur_date).days, 1), 30)
                row = {
                    "lag_1": cur_prices[-1],
                    "lag_2": cur_prices[-2],
                    "lag_3": cur_prices[-3],
                    "lag_5": cur_prices[-5],
                    "lag_7": cur_prices[-7],
                    "lag_14": cur_prices[-14],
                    "ma_3": float(np.mean(cur_prices[-3:])),
                    "ma_7": float(np.mean(cur_prices[-7:])),
                    "ma_14": float(np.mean(cur_prices[-14:])),
                    "std_7": float(np.std(cur_prices[-7:], ddof=1)),
                    "std_14": float(np.std(cur_prices[-14:], ddof=1)),
                    "pct_change_1": (cur_prices[-1] - cur_prices[-2]) / cur_prices[-2],
                    "pct_change_7": (cur_prices[-1] - cur_prices[-7]) / cur_prices[-7],
                    "ratio_ma7": cur_prices[-1] / float(np.mean(cur_prices[-7:])),
                    "ratio_ma14": cur_prices[-1] / float(np.mean(cur_prices[-14:])),
                    "days_since_last": gap_days,
                    "month": int(next_date.month),
                    "dayofweek": int(next_date.dayofweek),
                    "dayofyear": int(next_date.dayofyear),
                }
                log_ret = float(point_model.predict(pd.DataFrame([row]))[0])
                next_pred = cur_prices[-1] * math.exp(log_ret)
                cur_prices.append(next_pred)
                cur_date = next_date

            actuals.append(float(mdf["Modal_Price"].iloc[idx - 1 + 7]))
            preds_lgb.append(cur_prices[-1])
            preds_naive.append(anchor_price)
            origins_checked += 1

    return {
        "horizons_evaluated": origins_checked,
        "day7_mae_lgbm": round(float(mean_absolute_error(actuals, preds_lgb)), 2),
        "day7_rmse_lgbm": round(float(root_mean_squared_error(actuals, preds_lgb)), 2),
        "day7_mape_lgbm_pct": round(float(mean_absolute_percentage_error(actuals, preds_lgb) * 100), 2),
        "day7_mae_naive": round(float(mean_absolute_error(actuals, preds_naive)), 2),
        "day7_rmse_naive": round(float(root_mean_squared_error(actuals, preds_naive)), 2),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing extracted dataset: {DATA_PATH}")

    raw_df = pd.read_parquet(DATA_PATH)
    daily, prep_stats = prepare_daily_series(raw_df, start_date="2015-01-01")
    feat_df = build_features(daily)

    split_date = pd.Timestamp("2025-01-01")
    train_df = feat_df[feat_df["Arrival_Date"] < split_date].reset_index(drop=True)
    test_df = feat_df[feat_df["Arrival_Date"] >= split_date].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df["target_log_ret"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target_log_ret"]

    point_model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=40,
        random_state=42,
        verbose=-1,
    )
    point_model.fit(X_train, y_train)

    q10_model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.10,
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        random_state=42,
        verbose=-1,
    )
    q10_model.fit(X_train, y_train)

    q90_model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.90,
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        random_state=42,
        verbose=-1,
    )
    q90_model.fit(X_train, y_train)

    # Reconstruct actual Rs/Quintal predictions on out-of-time test set
    pred_log_ret = point_model.predict(X_test)
    p10_log_ret = q10_model.predict(X_test)
    p90_log_ret = q90_model.predict(X_test)

    y_true_price = test_df["Modal_Price"].to_numpy()
    lag1_price = test_df["lag_1"].to_numpy()
    y_pred_price = lag1_price * np.exp(pred_log_ret)
    y_pred_p10 = lag1_price * np.exp(p10_log_ret)
    y_pred_p90 = lag1_price * np.exp(p90_log_ret)

    mae_lgb = float(mean_absolute_error(y_true_price, y_pred_price))
    rmse_lgb = float(root_mean_squared_error(y_true_price, y_pred_price))
    mape_lgb = float(mean_absolute_percentage_error(y_true_price, y_pred_price) * 100.0)
    r2_lgb = float(r2_score(y_true_price, y_pred_price))

    mae_naive = float(mean_absolute_error(y_true_price, lag1_price))
    rmse_naive = float(root_mean_squared_error(y_true_price, lag1_price))
    mape_naive = float(mean_absolute_percentage_error(y_true_price, lag1_price) * 100.0)
    r2_naive = float(r2_score(y_true_price, lag1_price))

    coverage_80 = float(np.mean((y_true_price >= y_pred_p10) & (y_true_price <= y_pred_p90)) * 100.0)

    daily_test_raw = daily[daily["Arrival_Date"] >= split_date].copy()
    multistep_metrics = evaluate_multistep_7day(daily_test_raw, point_model)

    # Store recent 14-day trailing prices per canonical MP market for runtime inference context
    recent_market_tails: dict[str, dict] = {}
    for mkt, grp in daily.groupby("Market_Clean"):
        tail = grp.sort_values("Arrival_Date").tail(20)
        recent_market_tails[mkt] = {
            "last_date": tail["Arrival_Date"].iloc[-1].date().isoformat(),
            "prices": [round(float(x), 2) for x in tail["Modal_Price"].tolist()],
            "dates": [d.date().isoformat() for d in tail["Arrival_Date"].tolist()],
        }

    metrics = {
        "dataset": str(DATA_PATH.name),
        "state": "Madhya Pradesh",
        "commodity": "Soyabean",
        "prep_stats": prep_stats,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_period": f"{train_df['Arrival_Date'].min().date()} to {train_df['Arrival_Date'].max().date()}",
        "test_period": f"{test_df['Arrival_Date'].min().date()} to {test_df['Arrival_Date'].max().date()}",
        "one_step_test_metrics": {
            "lgbm_mae": round(mae_lgb, 2),
            "lgbm_rmse": round(rmse_lgb, 2),
            "lgbm_mape_pct": round(mape_lgb, 2),
            "lgbm_r2": round(r2_lgb, 4),
            "naive_mae": round(mae_naive, 2),
            "naive_rmse": round(rmse_naive, 2),
            "naive_mape_pct": round(mape_naive, 2),
            "naive_r2": round(r2_naive, 4),
            "p10_p90_interval_coverage_pct": round(coverage_80, 2),
        },
        "seven_step_test_metrics": multistep_metrics,
        "beats_naive_1step_mae": mae_lgb < mae_naive,
    }

    print(json.dumps(metrics, indent=2))

    # Only save model artifact if LightGBM outperforms or validates cleanly against naive baseline
    if not metrics["beats_naive_1step_mae"]:
        raise RuntimeError(
            f"Validation check failed: LGBM MAE ({mae_lgb:.2f}) did not beat naive MAE ({mae_naive:.2f})."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "point_model": point_model,
        "q10_model": q10_model,
        "q90_model": q90_model,
        "feature_cols": FEATURE_COLS,
        "metrics": metrics,
        "recent_market_tails": recent_market_tails,
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved validated LightGBM artifact to: {MODEL_PATH}")
    print(f"Saved metrics report to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
