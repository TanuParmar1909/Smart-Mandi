from __future__ import annotations

import math
from typing import Any

from market.services.forecasting import forecast_prices


def optimize_sell_time(
    commodity: str,
    quantity_quintals: float,
    current_price: float | None = None,
    expected_price: float | None = None,
    storage_cost: float = 1000.0,
    transport_cost: float = 1500.0,
    state: str = "",
    market: str = "",
    horizon_days: int = 7,
) -> dict[str, Any]:
    """
    Compare 'Sell Now' vs 'Wait and Sell' with risk-aware downside/upside analysis.
    Uses official AGMARKNET anchor price + forecast when custom prices are omitted.
    """
    quantity = float(quantity_quintals)
    storage = float(storage_cost)
    transport = float(transport_cost)

    if (
        not all(math.isfinite(x) for x in (quantity, storage, transport))
        or quantity <= 0
        or storage < 0
        or transport < 0
    ):
        raise ValueError("Quantity must be > 0 and costs must be >= 0.")

    forecast = forecast_prices(commodity=commodity, state=state, market=market, horizon_days=15)

    used_forecast_current = current_price is None
    used_forecast_expected = expected_price is None

    curr_p = float(current_price) if current_price is not None else float(forecast["current_price"])
    clamped_horizon = max(1, min(int(horizon_days), len(forecast["series"]) - 1))
    target_pt = forecast["series"][clamped_horizon]
    exp_p = float(expected_price) if expected_price is not None else float(target_pt["expected"])

    if not all(math.isfinite(x) for x in (curr_p, exp_p)) or curr_p < 0 or exp_p < 0:
        raise ValueError("Prices must be finite non-negative numbers.")

    vol_ratio = forecast["risk_spread_pct"] / 100.0
    exp_low = (
        float(target_pt["lower"])
        if used_forecast_expected
        else round(max(0.0, exp_p * (1.0 - vol_ratio)), 2)
    )
    exp_high = (
        float(target_pt["upper"])
        if used_forecast_expected
        else round(exp_p * (1.0 + vol_ratio), 2)
    )

    sell_now_gross = round(quantity * curr_p, 2)
    sell_now_net = round(sell_now_gross - transport, 2)

    wait_sell_gross = round(quantity * exp_p, 2)
    wait_sell_net = round(wait_sell_gross - storage - transport, 2)

    downside_wait_net = round((quantity * exp_low) - storage - transport, 2)
    upside_wait_net = round((quantity * exp_high) - storage - transport, 2)
    break_even_price = round(curr_p + (storage / quantity), 2)
    net_difference = round(wait_sell_net - sell_now_net, 2)

    if wait_sell_net > sell_now_net:
        if downside_wait_net >= sell_now_net * 0.97:
            action = "Wait & Sell"
            summary = (
                f"Waiting offers an estimated +₹{abs(net_difference):,.2f} higher net return "
                f"(break-even price: ₹{break_even_price:,.2f}/qtl), and downside scenario "
                f"(₹{downside_wait_net:,.2f}) remains close to selling now."
            )
        else:
            action = "Wait with Caution (Medium/High Risk)"
            summary = (
                f"Expected return is +₹{abs(net_difference):,.2f} higher if price reaches ₹{exp_p:,.2f}/qtl, "
                f"but downside risk could reduce net return to ₹{downside_wait_net:,.2f} "
                f"(below Sell Now: ₹{sell_now_net:,.2f})."
            )
    elif sell_now_net > wait_sell_net:
        action = "Sell Now"
        summary = (
            f"Selling now yields ₹{abs(net_difference):,.2f} more than waiting after deducting "
            f"₹{storage:,.2f} in storage costs (break-even needed: ₹{break_even_price:,.2f}/qtl)."
        )
    else:
        action = "Neutral (Sell Now Preferred)"
        summary = (
            "Both options yield virtually the same net return; selling now avoids storage and price volatility risk."
        )

    return {
        "commodity": commodity,
        "state": forecast["state"],
        "market": forecast["market"],
        "quantity_quintals": quantity,
        "current_price": round(curr_p, 2),
        "expected_price": round(exp_p, 2),
        "expected_low": round(exp_low, 2),
        "expected_high": round(exp_high, 2),
        "storage_cost": round(storage, 2),
        "transport_cost": round(transport, 2),
        "sell_now_gross": sell_now_gross,
        "sell_now_net": sell_now_net,
        "wait_sell_gross": wait_sell_gross,
        "wait_sell_net": wait_sell_net,
        "downside_wait_net": downside_wait_net,
        "upside_wait_net": upside_wait_net,
        "break_even_price": break_even_price,
        "net_difference": net_difference,
        "risk_level": forecast["risk_level"],
        "action": action,
        "summary": summary,
        "used_real_anchor": forecast["anchor"]["is_real_anchor"] and used_forecast_current,
        "is_demo_forecast": forecast["is_demo_forecast"] if used_forecast_expected else False,
        "data_badge": (
            forecast["data_badge"]
            if used_forecast_expected
            else "User-Entered Scenario Calculation"
        ),
    }
