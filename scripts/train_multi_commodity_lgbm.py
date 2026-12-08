"""
Train and chronologically evaluate separate LightGBM + P10/P90 quantile models
for 8 major Indian agricultural commodities using 2018-2026 AGMARKNET daily records.

Train set: 2018-01-01 to 2024-12-31
Test set : 2025-01-01 to 2026-04-20 (strict chronological holdout)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed" / "commodities"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "multi_commodity_metrics.json"

COMMODITIES = {
    "Soyabean": "soyabean",
    "Wheat": "wheat",
    "Onion": "onion",
    "Potato": "potato",
    "Tomato": "tomato",
    "Cotton": "cotton",
    "Mustard": "mustard",
    "Maize": "maize",
}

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


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Arrival_Date"] = pd.to_datetime(work["Arrival_Date"])
    work = work[(work["Modal_Price"] >= 100.0) & (work["Modal_Price"] <= 30000.0)].copy()
    work = work.sort_values(["State", "Market_Clean", "Arrival_Date"]).reset_index(drop=True)

    g = work.groupby(["State", "Market_Clean"])["Modal_Price"]
    work["lag_1"] = g.shift(1)
    work["lag_2"] = g.shift(2)
    work["lag_3"] = g.shift(3)
    work["lag_5"] = g.shift(5)
    work["lag_7"] = g.shift(7)
    work["lag_14"] = g.shift(14)

    shifted = g.shift(1)
    grp_keys = [work["State"], work["Market_Clean"]]
    work["ma_3"] = shifted.groupby(grp_keys).rolling(3).mean().reset_index(level=[0, 1], drop=True)
    work["ma_7"] = shifted.groupby(grp_keys).rolling(7).mean().reset_index(level=[0, 1], drop=True)
    work["ma_14"] = shifted.groupby(grp_keys).rolling(14).mean().reset_index(level=[0, 1], drop=True)
    work["std_7"] = (
        shifted.groupby(grp_keys).rolling(7).std().fillna(0.0).reset_index(level=[0, 1], drop=True)
    )
    work["std_14"] = (
        shifted.groupby(grp_keys).rolling(14).std().fillna(0.0).reset_index(level=[0, 1], drop=True)
    )

    work["pct_change_1"] = (work["lag_1"] - work["lag_2"]) / work["lag_2"]
    work["pct_change_7"] = (work["lag_1"] - work["lag_7"]) / work["lag_7"]
    work["ratio_ma7"] = work["lag_1"] / work["ma_7"]
    work["ratio_ma14"] = work["lag_1"] / work["ma_14"]

    work["days_since_last"] = (
        work.groupby(["State", "Market_Clean"])["Arrival_Date"].diff().dt.days.clip(lower=1, upper=30)
    )
    work["month"] = work["Arrival_Date"].dt.month
    work["dayofweek"] = work["Arrival_Date"].dt.day_of_week
    work["dayofyear"] = work["Arrival_Date"].dt.day_of_year

    work["target_log_ret"] = np.log(work["Modal_Price"] / work["lag_1"])

    feat_df = work.dropna(subset=FEATURE_COLS + ["target_log_ret"]).copy()
    feat_df = feat_df[feat_df["target_log_ret"].abs() <= 0.45].reset_index(drop=True)
    return feat_df


def evaluate_multistep_7day(
    daily_test: pd.DataFrame, point_model: lgb.LGBMRegressor, max_origins: int = 200
) -> dict:
    top_pairs = (
        daily_test.groupby(["State", "Market_Clean"])
        .size()
        .sort_values(ascending=False)
        .head(20)
        .index.tolist()
    )
    actuals, preds_lgb, preds_naive = [], [], []
    origins_checked = 0

    for st, mkt in top_pairs:
        mdf = (
            daily_test[(daily_test["State"] == st) & (daily_test["Market_Clean"] == mkt)]
            .sort_values("Arrival_Date")
            .reset_index(drop=True)
        )
        if len(mdf) < 30:
            continue
        for idx in range(15, len(mdf) - 7, 12):
            if origins_checked >= max_origins:
                break
            history_prices = mdf["Modal_Price"].iloc[:idx].tolist()
            anchor_date = pd.Timestamp(mdf["Arrival_Date"].iloc[idx - 1])
            anchor_price = float(history_prices[-1])
            cur_prices = list(history_prices)
            cur_date = anchor_date

            for step in range(1, 8):
                next_date = pd.Timestamp(mdf["Arrival_Date"].iloc[idx - 1 + step])
                gap_days = min(max((next_date - cur_date).days, 1), 30)
                ma_3 = float(np.mean(cur_prices[-3:]))
                ma_7 = float(np.mean(cur_prices[-7:]))
                ma_14 = float(np.mean(cur_prices[-14:]))
                row = {
                    "lag_1": cur_prices[-1],
                    "lag_2": cur_prices[-2],
                    "lag_3": cur_prices[-3],
                    "lag_5": cur_prices[-5],
                    "lag_7": cur_prices[-7],
                    "lag_14": cur_prices[-14],
                    "ma_3": ma_3,
                    "ma_7": ma_7,
                    "ma_14": ma_14,
                    "std_7": float(np.std(cur_prices[-7:], ddof=1)),
                    "std_14": float(np.std(cur_prices[-14:], ddof=1)),
                    "pct_change_1": (cur_prices[-1] - cur_prices[-2]) / max(cur_prices[-2], 1.0),
                    "pct_change_7": (cur_prices[-1] - cur_prices[-7]) / max(cur_prices[-7], 1.0),
                    "ratio_ma7": cur_prices[-1] / max(ma_7, 1.0),
                    "ratio_ma14": cur_prices[-1] / max(ma_14, 1.0),
                    "days_since_last": gap_days,
                    "month": int(next_date.month),
                    "dayofweek": int(next_date.day_of_week),
                    "dayofyear": int(next_date.day_of_year),
                }
                log_ret = float(point_model.predict(pd.DataFrame([row]))[0])
                cur_prices.append(cur_prices[-1] * math.exp(log_ret))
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


def train_single_commodity(commodity: str, slug: str) -> dict:
    parquet_path = DATA_DIR / f"{slug}.parquet"
    raw_df = pd.read_parquet(parquet_path)
    feat_df = build_features(raw_df)

    split_date = pd.Timestamp("2025-01-01")
    train_df = feat_df[feat_df["Arrival_Date"] < split_date].reset_index(drop=True)
    test_df = feat_df[feat_df["Arrival_Date"] >= split_date].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df["target_log_ret"]
    X_test = test_df[FEATURE_COLS]

    point_model = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=50,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    point_model.fit(X_train, y_train)

    q10_model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.10,
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=50,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    q10_model.fit(X_train, y_train)

    q90_model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.90,
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=50,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    q90_model.fit(X_train, y_train)

    y_true = test_df["Modal_Price"].to_numpy()
    lag1 = test_df["lag_1"].to_numpy()
    y_pred = lag1 * np.exp(point_model.predict(X_test))
    y_p10 = lag1 * np.exp(q10_model.predict(X_test))
    y_p90 = lag1 * np.exp(q90_model.predict(X_test))

    mae_lgb = float(mean_absolute_error(y_true, y_pred))
    rmse_lgb = float(root_mean_squared_error(y_true, y_pred))
    mape_lgb = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    r2_lgb = float(r2_score(y_true, y_pred))

    mae_naive = float(mean_absolute_error(y_true, lag1))
    rmse_naive = float(root_mean_squared_error(y_true, lag1))
    mape_naive = float(mean_absolute_percentage_error(y_true, lag1) * 100.0)
    r2_naive = float(r2_score(y_true, lag1))
    coverage_80 = float(np.mean((y_true >= y_p10) & (y_true <= y_p90)) * 100.0)

    raw_df_dt = raw_df.copy()
    raw_df_dt["Arrival_Date"] = pd.to_datetime(raw_df_dt["Arrival_Date"])
    daily_test = raw_df_dt[raw_df_dt["Arrival_Date"] >= split_date]
    multistep = evaluate_multistep_7day(daily_test, point_model)

    beats_naive = mae_lgb < mae_naive
    feat_importance = {
        col: int(imp)
        for col, imp in zip(FEATURE_COLS, point_model.feature_importances_)
    }

    metrics = {
        "commodity": commodity,
        "slug": slug,
        "states_count": int(raw_df["State"].nunique()),
        "markets_count": int(raw_df["Market_Clean"].nunique()),
        "total_daily_rows": len(raw_df),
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
        "seven_step_test_metrics": multistep,
        "beats_naive_1step_mae": beats_naive,
        "feature_importance": feat_importance,
    }

    if beats_naive:
        out_model = MODELS_DIR / f"lgbm_{slug}.joblib"
        joblib.dump(
            {
                "point_model": point_model,
                "q10_model": q10_model,
                "q90_model": q90_model,
                "feature_cols": FEATURE_COLS,
                "metrics": metrics,
            },
            out_model,
            compress=3,
        )
        print(
            f"[{commodity}] VALIDATED & SAVED -> MAE={mae_lgb:.2f} (Naive {mae_naive:.2f}), "
            f"MAPE={mape_lgb:.2f}%, R2={r2_lgb:.4f}, 7dMAE={multistep['day7_mae_lgbm']:.2f}"
        )
    else:
        print(f"[{commodity}] SKIPPED SAVE (did not beat naive): LGBM={mae_lgb:.2f} vs Naive={mae_naive:.2f}")

    return metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for comm, slug in COMMODITIES.items():
        all_metrics[comm] = train_single_commodity(comm, slug)
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved combined multi-commodity metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
