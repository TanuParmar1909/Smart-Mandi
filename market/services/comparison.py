from __future__ import annotations

import hashlib
from typing import Any

from market.models import MandiPriceRecord

DEMO_MANDI_FALLBACK = [
    {"state": "Madhya Pradesh", "district": "Indore", "market": "Indore (Demo)", "modal_price": 4500.0, "min_price": 4350.0, "max_price": 4650.0, "distance_km": 30, "transport_cost": 1500.0},
    {"state": "Madhya Pradesh", "district": "Ujjain", "market": "Ujjain (Demo)", "modal_price": 4700.0, "min_price": 4550.0, "max_price": 4850.0, "distance_km": 55, "transport_cost": 2500.0},
    {"state": "Madhya Pradesh", "district": "Bhopal", "market": "Bhopal (Demo)", "modal_price": 4600.0, "min_price": 4450.0, "max_price": 4750.0, "distance_km": 65, "transport_cost": 3500.0},
]


def _estimate_demo_distance_km(market_name: str) -> int:
    digest = hashlib.md5(market_name.encode("utf-8")).hexdigest()
    return 18 + (int(digest[:4], 16) % 85)


def compare_mandis(
    commodity: str,
    quantity_quintals: float = 100.0,
    state: str = "",
    transport_rate_per_km_per_qtl: float = 0.65,
    max_results: int = 15,
) -> dict[str, Any]:
    """
    Compare mandis for a commodity using official AGMARKNET prices from SQLite.
    Because AGMARKNET lacks farm-to-mandi coordinates, distance/transport costs are
    explicitly marked as estimated demo logistics values unless customized by the user.
    """
    quantity_quintals = max(float(quantity_quintals), 1.0)
    qs = MandiPriceRecord.objects.filter(is_demo=False, commodity__iexact=commodity.strip())
    if state:
        qs = qs.filter(state__iexact=state.strip())

    records = list(qs.order_by("-arrival_date", "-modal_price"))
    if not records and commodity.strip().lower() == "soybean":
        qs = MandiPriceRecord.objects.filter(is_demo=False, commodity__iexact="Soyabean")
        if state:
            qs = qs.filter(state__iexact=state.strip())
        records = list(qs.order_by("-arrival_date", "-modal_price"))

    if not records:
        rows = []
        for item in DEMO_MANDI_FALLBACK:
            gross = item["modal_price"] * quantity_quintals
            net = gross - item["transport_cost"]
            rows.append(
                {
                    "state": item["state"],
                    "district": item["district"],
                    "market": item["market"],
                    "variety": "Demo",
                    "grade": "FAQ",
                    "arrival_date": "Demo",
                    "modal_price": item["modal_price"],
                    "min_price": item["min_price"],
                    "max_price": item["max_price"],
                    "spread_pct": 6.67,
                    "distance_km": item["distance_km"],
                    "transport_cost": item["transport_cost"],
                    "gross_revenue": round(gross, 2),
                    "net_return": round(net, 2),
                    "is_real_price": False,
                    "transport_is_demo": True,
                }
            )
        rows.sort(key=lambda r: r["net_return"], reverse=True)
        for idx, r in enumerate(rows):
            r["status"] = "Best Net Return" if idx == 0 else "Demo Option"
        return {
            "commodity": commodity,
            "state_filter": state or "All States",
            "quantity_quintals": quantity_quintals,
            "is_demo_prices": True,
            "transport_is_demo": True,
            "data_badge": "DEMO DATA (No matching AGMARKNET rows)",
            "mandis": rows,
            "best_mandi": rows[0],
        }

    # Deduplicate by (state, district, market) keeping highest modal price (or first latest entry)
    unique_markets: dict[tuple[str, str, str], MandiPriceRecord] = {}
    for rec in records:
        key = (rec.state, rec.district, rec.market)
        if key not in unique_markets:
            unique_markets[key] = rec

    rows = []
    for rec in unique_markets.values():
        distance_km = _estimate_demo_distance_km(f"{rec.state}:{rec.market}")
        transport_cost = round(distance_km * float(transport_rate_per_km_per_qtl) * quantity_quintals, 2)
        gross_revenue = round(rec.modal_price * quantity_quintals, 2)
        net_return = round(gross_revenue - transport_cost, 2)
        spread_pct = round(
            ((rec.max_price - rec.min_price) / max(rec.modal_price, 1.0)) * 100.0, 2
        )
        rows.append(
            {
                "state": rec.state,
                "district": rec.district,
                "market": rec.market,
                "variety": rec.variety or "-",
                "grade": rec.grade or "-",
                "arrival_date": rec.arrival_date.isoformat(),
                "modal_price": round(rec.modal_price, 2),
                "min_price": round(rec.min_price, 2),
                "max_price": round(rec.max_price, 2),
                "spread_pct": spread_pct,
                "distance_km": distance_km,
                "transport_cost": transport_cost,
                "gross_revenue": gross_revenue,
                "net_return": net_return,
                "is_real_price": True,
                "transport_is_demo": True,
            }
        )

    rows.sort(key=lambda r: r["net_return"], reverse=True)
    rows = rows[:max_results]
    best_net = rows[0]["net_return"]

    for idx, r in enumerate(rows):
        if idx == 0:
            r["status"] = "Best Net Return"
        elif r["spread_pct"] >= 20.0:
            r["status"] = "High Price Spread"
        elif r["net_return"] >= best_net * 0.95:
            r["status"] = "Competitive"
        else:
            r["status"] = "Standard"

    return {
        "commodity": commodity,
        "state_filter": state or "All States",
        "quantity_quintals": quantity_quintals,
        "total_markets_found": len(unique_markets),
        "is_demo_prices": False,
        "transport_is_demo": True,
        "data_badge": f"Official AGMARKNET Prices ({rows[0]['arrival_date']}) + Demo Transport Estimates",
        "mandis": rows,
        "best_mandi": rows[0],
    }
