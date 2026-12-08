import json
from typing import Any

from django.db.models import Count
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods

from market.models import MandiPriceRecord, StateMonthlySummary
from market.services.comparison import compare_mandis
from market.services.forecasting import forecast_prices
from market.services.optimization import optimize_sell_time


def _get_dataset_stats() -> dict[str, Any]:
    real_qs = MandiPriceRecord.objects.filter(is_demo=False)
    total_real = real_qs.count()
    states_count = real_qs.values("state").distinct().count()
    markets_count = real_qs.values("market").distinct().count()
    commodities_count = real_qs.values("commodity").distinct().count()
    latest_rec = real_qs.order_by("-arrival_date").first()
    return {
        "total_real_records": total_real,
        "states_count": states_count,
        "markets_count": markets_count,
        "commodities_count": commodities_count,
        "latest_date": latest_rec.arrival_date.isoformat() if latest_rec else None,
        "monthly_summary_states": StateMonthlySummary.objects.count(),
    }


def _get_filter_options(state: str = "", commodity: str = "") -> dict[str, Any]:
    real_qs = MandiPriceRecord.objects.filter(is_demo=False)
    states = list(real_qs.values_list("state", flat=True).distinct().order_by("state"))

    comm_qs = real_qs
    if state:
        comm_qs = comm_qs.filter(state__iexact=state)
    # Put widely reported commodities first while keeping all available ones accessible
    top_commodities = list(
        comm_qs.values("commodity")
        .annotate(cnt=Count("id"))
        .order_by("-cnt", "commodity")
        .values_list("commodity", flat=True)
    )

    mkt_qs = real_qs
    if state:
        mkt_qs = mkt_qs.filter(state__iexact=state)
    if commodity:
        mkt_qs = mkt_qs.filter(commodity__iexact=commodity)
    market_rows = list(
        mkt_qs.values("market", "district", "state")
        .distinct()
        .order_by("market", "state", "district")
    )
    markets = []
    seen_markets = set()
    for row in market_rows:
        if row["market"] not in seen_markets:
            seen_markets.add(row["market"])
            markets.append(row["market"])

    return {
        "states": states,
        "commodities": top_commodities,
        "markets": markets,
        "market_details": market_rows,
    }


# ---------- HTML Page Views ----------


def home_view(request):
    context = {"stats": _get_dataset_stats()}
    return render(request, "market/index.html", context)


def dashboard_view(request):
    options = _get_filter_options()
    context = {
        "stats": _get_dataset_stats(),
        "states": options["states"],
        "commodities": options["commodities"],
    }
    return render(request, "market/dashboard.html", context)


def price_forecast_view(request):
    options = _get_filter_options()
    default_commodity = "Soyabean" if "Soyabean" in options["commodities"] else (
        options["commodities"][0] if options["commodities"] else ""
    )
    default_options = _get_filter_options(commodity=default_commodity) if default_commodity else options
    context = {
        "stats": _get_dataset_stats(),
        "states": options["states"],
        "commodities": options["commodities"],
        "markets": default_options["market_details"],
    }
    return render(request, "market/price-forecast.html", context)


def mandi_comparison_view(request):
    options = _get_filter_options()
    context = {
        "stats": _get_dataset_stats(),
        "states": options["states"],
        "commodities": options["commodities"],
    }
    return render(request, "market/mandi-comparison.html", context)


def sell_optimization_view(request):
    options = _get_filter_options()
    context = {
        "stats": _get_dataset_stats(),
        "states": options["states"],
        "commodities": options["commodities"],
    }
    return render(request, "market/sell-optimization.html", context)


# ---------- JSON API Endpoints ----------


@require_GET
def api_health(request):
    return JsonResponse({"status": "ok", "database": "sqlite", **_get_dataset_stats()})


@require_GET
def api_metadata(request):
    state = request.GET.get("state", "").strip()
    commodity = request.GET.get("commodity", "").strip()
    return JsonResponse(_get_filter_options(state=state, commodity=commodity))


@require_GET
def api_dashboard(request):
    commodity = request.GET.get("commodity", "Soyabean").strip() or "Soyabean"
    state = request.GET.get("state", "").strip()
    market = request.GET.get("market", "").strip()

    forecast = forecast_prices(commodity=commodity, state=state, market=market, horizon_days=15)
    comparison = compare_mandis(commodity=commodity, quantity_quintals=100, state=state, max_results=5)
    best = comparison["best_mandi"]

    opt = optimize_sell_time(
        commodity=commodity,
        quantity_quintals=100,
        state=state,
        market=market,
        horizon_days=7,
    )

    monthly_rows = []
    if "soy" in commodity.lower():
        monthly_rows = list(
            StateMonthlySummary.objects.values(
                "state",
                "price_nov_2026",
                "price_oct_2026",
                "price_nov_2025",
                "mom_change_pct",
                "yoy_change_pct",
            )
        )

    return JsonResponse(
        {
            "commodity": commodity,
            "state": forecast["state"],
            "market": forecast["market"],
            "current_price": forecast["current_price"],
            "expected_price_7d": forecast["day_7_price"],
            "expected_price_15d": forecast["day_15_price"],
            "best_mandi_name": f"{best['market']} ({best['state']})",
            "best_mandi_price": best["modal_price"],
            "risk_level": forecast["risk_level"],
            "risk_spread_pct": forecast["risk_spread_pct"],
            "is_real_anchor": forecast["anchor"]["is_real_anchor"],
            "is_demo_forecast": forecast["is_demo_forecast"],
            "data_badge": forecast["data_badge"],
            "recommendation_action": opt["action"],
            "recommendation_summary": opt["summary"],
            "anchor": forecast["anchor"],
            "monthly_summary": monthly_rows,
        }
    )


@require_GET
def api_forecast(request):
    commodity = request.GET.get("commodity", "Soyabean").strip() or "Soyabean"
    state = request.GET.get("state", "").strip()
    market = request.GET.get("market", "").strip()
    try:
        horizon = int(request.GET.get("horizon", 15))
    except ValueError:
        horizon = 15

    result = forecast_prices(commodity=commodity, state=state, market=market, horizon_days=horizon)
    return JsonResponse(result)


@require_GET
def api_compare_mandis(request):
    commodity = request.GET.get("commodity", "Soyabean").strip() or "Soyabean"
    state = request.GET.get("state", "").strip()
    try:
        quantity = float(request.GET.get("quantity", 100))
        transport_rate = float(request.GET.get("transport_rate", 0.65))
    except ValueError:
        return JsonResponse({"error": "Invalid numeric parameter."}, status=400)

    if quantity <= 0 or transport_rate < 0:
        return JsonResponse(
            {"error": "Quantity must be > 0 and transport rate must be >= 0."}, status=400
        )

    result = compare_mandis(
        commodity=commodity,
        quantity_quintals=quantity,
        state=state,
        transport_rate_per_km_per_qtl=transport_rate,
    )
    return JsonResponse(result)


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_optimize_sell(request):
    if request.method == "POST":
        try:
            payload = json.loads(request.body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return JsonResponse({"error": "Invalid JSON body."}, status=400)
    else:
        payload = request.GET

    commodity = str(payload.get("commodity", "Soyabean")).strip() or "Soyabean"
    state = str(payload.get("state", "")).strip()
    market = str(payload.get("market", "")).strip()

    def _opt_float(val, default=None):
        if val is None or str(val).strip() == "":
            return default
        return float(val)

    try:
        quantity = _opt_float(payload.get("quantity"), 100.0)
        current_price = _opt_float(payload.get("current_price"), None)
        expected_price = _opt_float(payload.get("expected_price"), None)
        storage_cost = _opt_float(payload.get("storage_cost"), 1000.0)
        transport_cost = _opt_float(payload.get("transport_cost"), 1500.0)
        horizon_days = int(payload.get("horizon", 7))
        result = optimize_sell_time(
            commodity=commodity,
            quantity_quintals=quantity,
            current_price=current_price,
            expected_price=expected_price,
            storage_cost=storage_cost,
            transport_cost=transport_cost,
            state=state,
            market=market,
            horizon_days=horizon_days,
        )
    except (ValueError, TypeError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse(result)
