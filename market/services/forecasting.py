from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
import math
from pathlib import Path
import re
from statistics import median
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from market.models import MandiPriceRecord, StateMonthlySummary

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
MP_SOYBEAN_MODEL_PATH = MODELS_DIR / "mp_soybean_lgbm.joblib"

VALIDATED_COMMODITY_SLUGS: dict[str, str] = {
    "soyabean": "soyabean",
    "wheat": "wheat",
    "cotton": "cotton",
    "mustard": "mustard",
    "maize": "maize",
}

# Clearly labelled fallback defaults used ONLY if no AGMARKNET record exists for a query.
DEMO_CROP_DEFAULTS: dict[str, dict[str, Any]] = {
    "Soyabean": {"price": 7150.0, "volatility": 0.045, "trend": 0.035},
    "Wheat": {"price": 2600.0, "volatility": 0.025, "trend": 0.020},
    "Onion": {"price": 2100.0, "volatility": 0.085, "trend": 0.040},
    "Cotton": {"price": 6800.0, "volatility": 0.040, "trend": 0.025},
    "Tomato": {"price": 2400.0, "volatility": 0.095, "trend": 0.030},
    "Potato": {"price": 1750.0, "volatility": 0.060, "trend": 0.020},
}


def get_anchor_price(commodity: str, state: str = "", market: str = "") -> dict[str, Any]:
    """Resolve the best genuine AGMARKNET current price anchor for a commodity/state/market."""
    qs = MandiPriceRecord.objects.filter(is_demo=False, commodity__iexact=commodity.strip())

    if state and market:
        exact = qs.filter(state__iexact=state.strip(), market__iexact=market.strip()).order_by(
            "-arrival_date", "-modal_price"
        )
        if exact.exists():
            rec = exact.first()
            return {
                "modal_price": round(rec.modal_price, 2),
                "min_price": round(rec.min_price, 2),
                "max_price": round(rec.max_price, 2),
                "arrival_date": rec.arrival_date.isoformat(),
                "state": rec.state,
                "district": rec.district,
                "market": rec.market,
                "variety": rec.variety,
                "grade": rec.grade,
                "anchor_scope": "exact_mandi",
                "is_real_anchor": True,
                "source": rec.source,
            }

    if market:
        by_market = qs.filter(market__iexact=market.strip()).order_by("-arrival_date", "-modal_price")
        if by_market.exists():
            rec = by_market.first()
            return {
                "modal_price": round(rec.modal_price, 2),
                "min_price": round(rec.min_price, 2),
                "max_price": round(rec.max_price, 2),
                "arrival_date": rec.arrival_date.isoformat(),
                "state": rec.state,
                "district": rec.district,
                "market": rec.market,
                "variety": rec.variety,
                "grade": rec.grade,
                "anchor_scope": "exact_mandi",
                "is_real_anchor": True,
                "source": rec.source,
            }

    if state:
        by_state = list(qs.filter(state__iexact=state.strip()).order_by("-arrival_date"))
        if by_state:
            modals = [r.modal_price for r in by_state]
            mins = [r.min_price for r in by_state]
            maxs = [r.max_price for r in by_state]
            return {
                "modal_price": round(float(median(modals)), 2),
                "min_price": round(float(median(mins)), 2),
                "max_price": round(float(median(maxs)), 2),
                "arrival_date": by_state[0].arrival_date.isoformat(),
                "state": by_state[0].state,
                "district": f"{len(by_state)} mandi reports",
                "market": f"{by_state[0].state} State Median",
                "variety": "All",
                "grade": "All",
                "anchor_scope": "state_median",
                "is_real_anchor": True,
                "source": by_state[0].source,
            }

    all_rows = list(qs.order_by("-arrival_date"))
    if all_rows:
        modals = [r.modal_price for r in all_rows]
        mins = [r.min_price for r in all_rows]
        maxs = [r.max_price for r in all_rows]
        return {
            "modal_price": round(float(median(modals)), 2),
            "min_price": round(float(median(mins)), 2),
            "max_price": round(float(median(maxs)), 2),
            "arrival_date": all_rows[0].arrival_date.isoformat(),
            "state": "All India",
            "district": f"{len(all_rows)} mandi reports",
            "market": "National Median",
            "variety": "All",
            "grade": "All",
            "anchor_scope": "national_median",
            "is_real_anchor": True,
            "source": all_rows[0].source,
        }

    # Try alias Soyabean/Soybean
    if commodity.strip().lower() == "soybean":
        return get_anchor_price("Soyabean", state=state, market=market)

    demo_cfg = DEMO_CROP_DEFAULTS.get(commodity.strip().title(), {"price": 4500.0, "volatility": 0.05})
    base = demo_cfg["price"]
    return {
        "modal_price": round(base, 2),
        "min_price": round(base * 0.95, 2),
        "max_price": round(base * 1.05, 2),
        "arrival_date": date.today().isoformat(),
        "state": state or "Demo Region",
        "district": "Demo",
        "market": market or "Demo Mandi",
        "variety": "Demo",
        "grade": "FAQ",
        "anchor_scope": "demo_fallback",
        "is_real_anchor": False,
        "source": "demo_fallback",
    }


def train_and_forecast_lightgbm(
    history_df: pd.DataFrame, horizon_days: int = 15
) -> dict[str, Any]:
    """
    Train a LightGBM time-series regressor on genuine daily price history (>= 30 days)
    and generate iterative multi-step forecasts with residual-based risk bands.
    """
    df = history_df.sort_values("arrival_date").copy()
    daily = (
        df.groupby("arrival_date", as_index=False)["modal_price"]
        .median()
        .sort_values("arrival_date")
        .reset_index(drop=True)
    )
    daily["arrival_date"] = pd.to_datetime(daily["arrival_date"])

    def _build_features(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["lag_1"] = out["modal_price"].shift(1)
        out["lag_3"] = out["modal_price"].shift(3)
        out["lag_7"] = out["modal_price"].shift(7)
        out["ma_7"] = out["modal_price"].rolling(7).mean()
        out["std_7"] = out["modal_price"].rolling(7).std().fillna(0.0)
        out["dayofweek"] = out["arrival_date"].dt.dayofweek
        out["month"] = out["arrival_date"].dt.month
        return out

    feat_df = _build_features(daily).dropna().reset_index(drop=True)
    feature_cols = ["lag_1", "lag_3", "lag_7", "ma_7", "std_7", "dayofweek", "month"]
    X = feat_df[feature_cols]
    y = feat_df["modal_price"]

    model = LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)
    preds_in_sample = model.predict(X)
    residuals = y.to_numpy() - preds_in_sample
    resid_std = float(np.std(residuals)) if len(residuals) > 1 else float(y.iloc[-1] * 0.02)

    working = daily.copy()
    last_date = working["arrival_date"].iloc[-1]
    future_points = []

    for step in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=step)
        row_dict = {
            "lag_1": float(working["modal_price"].iloc[-1]),
            "lag_3": float(working["modal_price"].iloc[-3]),
            "lag_7": float(working["modal_price"].iloc[-7]),
            "ma_7": float(working["modal_price"].iloc[-7:].mean()),
            "std_7": float(working["modal_price"].iloc[-7:].std(ddof=1) or 0.0),
            "dayofweek": int(next_date.dayofweek),
            "month": int(next_date.month),
        }
        pred_val = float(model.predict(pd.DataFrame([row_dict]))[0])
        band = max(resid_std * math.sqrt(step) * 0.85, pred_val * 0.01)
        future_points.append(
            {
                "day_offset": step,
                "date": next_date.date().isoformat(),
                "expected": round(pred_val, 2),
                "lower": round(max(0.0, pred_val - band), 2),
                "upper": round(pred_val + band, 2),
            }
        )
        working = pd.concat(
            [working, pd.DataFrame([{"arrival_date": next_date, "modal_price": pred_val}])],
            ignore_index=True,
        )

    return {
        "future_points": future_points,
        "residual_std": round(resid_std, 2),
    }


def _classify_risk(volatility_ratio: float) -> str:
    if volatility_ratio >= 0.065:
        return "High"
    if volatility_ratio >= 0.03:
        return "Medium"
    return "Low"


@lru_cache(maxsize=10)
def _load_commodity_artifact(slug: str) -> dict[str, Any] | None:
    model_path = MODELS_DIR / f"lgbm_{slug}.joblib"
    if model_path.exists():
        return joblib.load(model_path)
    if slug == "soyabean" and MP_SOYBEAN_MODEL_PATH.exists():
        return joblib.load(MP_SOYBEAN_MODEL_PATH)
    return None


def _canonicalize_mp_market(name: str) -> str:
    cleaned = re.sub(r"\s+APMC$", "", str(name).strip(), flags=re.IGNORECASE).strip()
    if cleaned.lower() == "nalkehda":
        return "Nalkheda"
    return cleaned


def _forecast_with_commodity_artifact(
    artifact: dict[str, Any],
    commodity: str,
    anchor: dict[str, Any],
    horizon_days: int,
) -> dict[str, Any]:
    """Run 1..horizon_days recursive forecasting using a validated per-commodity LightGBM + quantile artifact."""
    point_model = artifact["point_model"]
    q10_model = artifact["q10_model"]
    q90_model = artifact["q90_model"]
    feature_cols = artifact["feature_cols"]
    metrics = artifact["metrics"]
    tails = artifact.get("recent_market_tails", {})

    current_price = float(anchor["modal_price"])
    anchor_dt = date.fromisoformat(anchor["arrival_date"])
    canon_mkt = _canonicalize_mp_market(anchor["market"])
    tail_info = tails.get(canon_mkt)

    use_tail = False
    if tail_info and len(tail_info.get("prices", [])) >= 14:
        tail_last_dt = date.fromisoformat(tail_info["last_date"])
        if 0 <= (anchor_dt - tail_last_dt).days <= 30:
            use_tail = True

    if use_tail:
        history_prices = [float(p) for p in tail_info["prices"][-14:]]
        history_source_note = f"continuous historical tail for {canon_mkt} through {tail_info['last_date']}"
    else:
        history_prices = [current_price] * 14
        history_source_note = f"anchored to {anchor['arrival_date']} AGMARKNET rate (stationary lag context)"

    cur_prices = list(history_prices)
    prev_half_low = max(current_price - float(anchor["min_price"]), current_price * 0.01)
    prev_half_high = max(float(anchor["max_price"]) - current_price, current_price * 0.01)

    series = [
        {
            "label": "Today",
            "date": anchor_dt.isoformat(),
            "expected": round(current_price, 2),
            "lower": round(float(anchor["min_price"]), 2),
            "upper": round(float(anchor["max_price"]), 2),
        }
    ]

    for step in range(1, horizon_days + 1):
        next_dt = anchor_dt + timedelta(days=step)
        ma_3 = float(np.mean(cur_prices[-3:]))
        ma_7 = float(np.mean(cur_prices[-7:]))
        ma_14 = float(np.mean(cur_prices[-14:]))
        std_7 = float(np.std(cur_prices[-7:], ddof=1))
        std_14 = float(np.std(cur_prices[-14:], ddof=1))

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
            "std_7": std_7,
            "std_14": std_14,
            "pct_change_1": (cur_prices[-1] - cur_prices[-2]) / max(cur_prices[-2], 1.0),
            "pct_change_7": (cur_prices[-1] - cur_prices[-7]) / max(cur_prices[-7], 1.0),
            "ratio_ma7": cur_prices[-1] / max(ma_7, 1.0),
            "ratio_ma14": cur_prices[-1] / max(ma_14, 1.0),
            "days_since_last": 1,
            "month": int(next_dt.month),
            "dayofweek": int(next_dt.weekday()),
            "dayofyear": int(next_dt.timetuple().tm_yday),
        }
        X_row = pd.DataFrame([row])[feature_cols]
        pred_ret = float(point_model.predict(X_row)[0])
        q10_ret = float(q10_model.predict(X_row)[0])
        q90_ret = float(q90_model.predict(X_row)[0])

        next_expected = cur_prices[-1] * math.exp(pred_ret)
        # Keep quantile uncertainty interval well-ordered and smoothly widening over horizon
        raw_half_low = max(next_expected - cur_prices[-1] * math.exp(q10_ret), next_expected * 0.012) * math.sqrt(step)
        raw_half_high = max(cur_prices[-1] * math.exp(q90_ret) - next_expected, next_expected * 0.012) * math.sqrt(step)
        half_low = max(raw_half_low, prev_half_low * 1.02)
        half_high = max(raw_half_high, prev_half_high * 1.02)
        prev_half_low = half_low
        prev_half_high = half_high

        next_low = max(0.0, next_expected - half_low)
        next_high = next_expected + half_high

        cur_prices.append(next_expected)

        series.append(
            {
                "label": f"Day +{step}",
                "date": next_dt.isoformat(),
                "expected": round(next_expected, 2),
                "lower": round(next_low, 2),
                "upper": round(next_high, 2),
            }
        )

    day_7_pt = series[min(7, len(series) - 1)]
    day_15_pt = series[min(15, len(series) - 1)]
    spread_ratio = (day_7_pt["upper"] - day_7_pt["lower"]) / max(2.0 * day_7_pt["expected"], 1.0)
    risk_level = _classify_risk(spread_ratio)
    one_step = metrics["one_step_test_metrics"]
    seven_step = metrics["seven_step_test_metrics"]
    total_rows = metrics.get("total_daily_rows") or metrics.get("prep_stats", {}).get("daily_market_rows", 0)
    states_cov = metrics.get("states_count", 1)
    markets_cov = metrics.get("markets_count", metrics.get("prep_stats", {}).get("canonical_markets", 0))

    return {
        "commodity": commodity,
        "state": anchor["state"],
        "market": anchor["market"],
        "anchor": anchor,
        "current_price": round(current_price, 2),
        "day_7_price": day_7_pt["expected"],
        "day_15_price": day_15_pt["expected"],
        "day_15_low": day_15_pt["lower"],
        "day_15_high": day_15_pt["upper"],
        "risk_level": risk_level,
        "risk_spread_pct": round(spread_ratio * 100.0, 2),
        "history_days_available": total_rows,
        "prediction_mode": "LIGHTGBM_ML",
        "ml_model_status": (
            f"Trained LightGBM (Test MAE ₹{one_step['lgbm_mae']}, MAPE {one_step['lgbm_mape_pct']}%)"
        ),
        "is_demo_forecast": False,
        "data_badge": f"LightGBM ML Forecast ({commodity} • {states_cov} states, {markets_cov} mandis)",
        "model_metrics": {
            "train_period": metrics["train_period"],
            "test_period": metrics["test_period"],
            "train_rows": metrics["train_rows"],
            "test_rows": metrics["test_rows"],
            "states_count": states_cov,
            "markets_count": markets_cov,
            "one_step_mae": one_step["lgbm_mae"],
            "one_step_rmse": one_step["lgbm_rmse"],
            "one_step_mape_pct": one_step["lgbm_mape_pct"],
            "one_step_r2": one_step["lgbm_r2"],
            "day7_mae": seven_step["day7_mae_lgbm"],
            "day7_mape_pct": seven_step["day7_mape_lgbm_pct"],
        },
        "disclaimer": (
            f"Forecast generated by trained LightGBM + P10/P90 quantile models for {commodity}, validated chronologically "
            f"across {states_cov} Indian states & {markets_cov} mandis ({metrics['train_period']} train, {metrics['test_period']} test; "
            f"1-day Test MAE ₹{one_step['lgbm_mae']}/qtl, MAPE {one_step['lgbm_mape_pct']}%, "
            f"7-day MAE ₹{seven_step['day7_mae_lgbm']}/qtl). "
            f"Anchored to official AGMARKNET rate ({anchor['arrival_date']}, {history_source_note})."
        ),
        "series": series,
    }


def forecast_prices(
    commodity: str,
    state: str = "",
    market: str = "",
    horizon_days: int = 15,
) -> dict[str, Any]:
    """
    Generate a 15-day price forecast and risk band.
    Uses LightGBM only when >= 30 genuine historical dates exist for the series;
    otherwise returns a clearly labelled DEMO baseline anchored to the official AGMARKNET price.
    """
    horizon_days = max(7, min(int(horizon_days), 30))
    anchor = get_anchor_price(commodity, state=state, market=market)

    lookup_commodity = (
        "Soyabean" if commodity.strip().lower() == "soybean" else commodity.strip()
    )

    slug = VALIDATED_COMMODITY_SLUGS.get(lookup_commodity.lower())
    if slug and anchor["is_real_anchor"]:
        artifact = _load_commodity_artifact(slug)
        if artifact is not None:
            return _forecast_with_commodity_artifact(
                artifact=artifact,
                commodity=commodity,
                anchor=anchor,
                horizon_days=horizon_days,
            )

    history_qs = MandiPriceRecord.objects.filter(
        is_demo=False,
        commodity__iexact=lookup_commodity,
    )
    if state:
        history_qs = history_qs.filter(state__iexact=state.strip())
    if market:
        history_qs = history_qs.filter(market__iexact=market.strip())

    distinct_dates = history_qs.values("arrival_date").distinct().count()

    if distinct_dates >= 30:
        hist_df = pd.DataFrame.from_records(
            history_qs.values("arrival_date", "modal_price")
        )
        lgb_result = train_and_forecast_lightgbm(hist_df, horizon_days=horizon_days)
        pts = lgb_result["future_points"]
        current_price = anchor["modal_price"]
        day_7 = next((p["expected"] for p in pts if p["day_offset"] == 7), pts[-1]["expected"])
        day_15 = next((p["expected"] for p in pts if p["day_offset"] == 15), pts[-1]["expected"])
        vol_ratio = lgb_result["residual_std"] / max(current_price, 1.0)
        risk_level = _classify_risk(vol_ratio)
        return {
            "commodity": commodity,
            "state": anchor["state"],
            "market": anchor["market"],
            "anchor": anchor,
            "current_price": current_price,
            "day_7_price": day_7,
            "day_15_price": day_15,
            "risk_level": risk_level,
            "risk_spread_pct": round(vol_ratio * 100, 2),
            "history_days_available": distinct_dates,
            "prediction_mode": "LIGHTGBM_ML",
            "ml_model_status": "Trained LightGBM Regressor",
            "is_demo_forecast": False,
            "data_badge": f"LightGBM ML Forecast ({distinct_dates} historical days)",
            "disclaimer": "Forecast generated using LightGBM trained on stored historical AGMARKNET daily records.",
            "series": [
                {
                    "label": "Today",
                    "date": anchor["arrival_date"],
                    "expected": current_price,
                    "lower": anchor["min_price"],
                    "upper": anchor["max_price"],
                }
            ]
            + [
                {
                    "label": f"Day +{p['day_offset']}",
                    "date": p["date"],
                    "expected": p["expected"],
                    "lower": p["lower"],
                    "upper": p["upper"],
                }
                for p in pts
            ],
        }

    # Insufficient genuine multi-day history -> Clearly labelled DEMO FORECAST
    current_price = anchor["modal_price"]
    raw_spread = (anchor["max_price"] - anchor["min_price"]) / max(current_price, 1.0)
    # Clamp intra-day spread to sensible demo volatility bounds (2.0% to 10.0%)
    vol_ratio = min(max(raw_spread * 0.45 if raw_spread > 0 else 0.035, 0.022), 0.10)

    # Check if Soyabean monthly summary exists for gentle directional context
    monthly_drift = 0.028
    if "soy" in commodity.lower() and anchor["state"] not in ("All India", "Demo Region"):
        ms = StateMonthlySummary.objects.filter(state__iexact=anchor["state"]).first()
        if ms and ms.mom_change_pct is not None:
            # Cap demo 15-day drift to a modest [-5%, +6%] window
            monthly_drift = max(-0.05, min(0.06, (ms.mom_change_pct / 100.0) * 0.35))
    else:
        cfg = DEMO_CROP_DEFAULTS.get(commodity.strip().title())
        if cfg:
            monthly_drift = cfg["trend"]

    anchor_dt = date.fromisoformat(anchor["arrival_date"])
    series = [
        {
            "label": "Today",
            "date": anchor_dt.isoformat(),
            "expected": round(current_price, 2),
            "lower": round(anchor["min_price"], 2),
            "upper": round(anchor["max_price"], 2),
        }
    ]

    for step in range(1, horizon_days + 1):
        progress = step / float(horizon_days)
        # Smooth illustrative curve with mild cycle
        wave = math.sin(step * 0.55) * (vol_ratio * 0.22)
        expected = current_price * (1.0 + monthly_drift * progress + wave)
        band = expected * vol_ratio * math.sqrt(step / 5.0)
        series.append(
            {
                "label": f"Day +{step}",
                "date": (anchor_dt + timedelta(days=step)).isoformat(),
                "expected": round(expected, 2),
                "lower": round(max(0.0, expected - band), 2),
                "upper": round(expected + band, 2),
            }
        )

    day_7 = series[min(7, len(series) - 1)]["expected"]
    day_15 = series[min(15, len(series) - 1)]["expected"]
    risk_level = _classify_risk(vol_ratio)

    return {
        "commodity": commodity,
        "state": anchor["state"],
        "market": anchor["market"],
        "anchor": anchor,
        "current_price": round(current_price, 2),
        "day_7_price": round(day_7, 2),
        "day_15_price": round(day_15, 2),
        "day_15_low": series[min(15, len(series) - 1)]["lower"],
        "day_15_high": series[min(15, len(series) - 1)]["upper"],
        "risk_level": risk_level,
        "risk_spread_pct": round(vol_ratio * 100, 2),
        "history_days_available": distinct_dates,
        "prediction_mode": "DEMO_BASELINE",
        "ml_model_status": "Not Trained (Insufficient Historical Data)",
        "is_demo_forecast": True,
        "data_badge": "DEMO FORECAST (Illustrative — 1-Day AGMARKNET Anchor)",
        "disclaimer": (
            f"Current price (₹{current_price:,.2f}/qtl) is anchored to official AGMARKNET data "
            f"({anchor['arrival_date']}), but only {distinct_dates} genuine historical date(s) exist in SQLite. "
            "Future 7-day and 15-day trajectory & risk bands are clearly labelled DEMO DATA, not a trained ML prediction."
        )
        if anchor["is_real_anchor"]
        else (
            "No matching AGMARKNET record found for this selection; both anchor and trajectory use DEMO DATA."
        ),
        "series": series,
    }
