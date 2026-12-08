from datetime import date, timedelta
import json

import pandas as pd
from django.test import Client, TestCase
from django.urls import reverse

from market.models import MandiPriceRecord, StateMonthlySummary
from market.services.forecasting import train_and_forecast_lightgbm


class MandiAIBackendTests(TestCase):
    def setUp(self):
        self.client = Client()
        MandiPriceRecord.objects.create(
            arrival_date=date(2026, 12, 6),
            state="Madhya Pradesh",
            district="Ujjain",
            market="Ujjain APMC",
            commodity="Soyabean",
            variety="Soyabeen",
            grade="FAQ",
            min_price=6800.0,
            max_price=7200.0,
            modal_price=7000.0,
            source="test_snapshot",
            is_demo=False,
        )
        MandiPriceRecord.objects.create(
            arrival_date=date(2026, 12, 6),
            state="Maharashtra",
            district="Pune",
            market="Pune APMC",
            commodity="Onion",
            variety="Red",
            grade="FAQ",
            min_price=1900.0,
            max_price=2400.0,
            modal_price=2200.0,
            source="test_snapshot",
            is_demo=False,
        )
        StateMonthlySummary.objects.create(
            commodity="Soyabean",
            state="Madhya Pradesh",
            price_nov_2026=7152.81,
            price_oct_2026=6386.53,
            price_nov_2025=4264.53,
            mom_change_pct=12.0,
            yoy_change_pct=67.7,
        )

    def test_pages_render_http_200(self):
        for route in ["home", "dashboard", "price_forecast", "mandi_comparison", "sell_optimization"]:
            resp = self.client.get(reverse(route))
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")

    def test_api_health_and_metadata(self):
        health = self.client.get(reverse("api_health"))
        self.assertEqual(health.status_code, 200)
        hdata = health.json()
        self.assertEqual(hdata["total_real_records"], 2)
        self.assertEqual(hdata["states_count"], 2)

        meta = self.client.get(reverse("api_metadata"), {"state": "Maharashtra"})
        self.assertEqual(meta.status_code, 200)
        self.assertIn("Onion", meta.json()["commodities"])
        self.assertIn("Pune APMC", meta.json()["markets"])
        self.assertEqual(meta.json()["market_details"][0]["market"], "Pune APMC")
        self.assertEqual(meta.json()["market_details"][0]["state"], "Maharashtra")

    def test_price_forecast_mandi_dropdown_uses_real_markets(self):
        resp = self.client.get(reverse("price_forecast"))
        self.assertEqual(resp.status_code, 200)
        html = resp.content.decode("utf-8")
        self.assertIn("Ujjain APMC — Ujjain, Madhya Pradesh", html)

    def test_forecast_labels_demo_when_insufficient_history(self):
        resp = self.client.get(
            reverse("api_forecast"),
            {"commodity": "Onion", "state": "Maharashtra", "market": "Pune APMC"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["anchor"]["is_real_anchor"])
        self.assertEqual(data["current_price"], 2200.0)
        self.assertTrue(data["is_demo_forecast"])
        self.assertEqual(data["prediction_mode"], "DEMO_BASELINE")
        self.assertIn("Not Trained", data["ml_model_status"])
        self.assertEqual(len(data["series"]), 16)

    def test_multi_commodity_lightgbm_and_demo_routing(self):
        MandiPriceRecord.objects.create(
            arrival_date=date(2026, 12, 6),
            state="Uttar Pradesh",
            district="Agra",
            market="Agra APMC",
            commodity="Wheat",
            variety="Dara",
            grade="FAQ",
            min_price=2450.0,
            max_price=2600.0,
            modal_price=2525.0,
            source="test_snapshot",
            is_demo=False,
        )
        wheat_resp = self.client.get(
            reverse("api_forecast"),
            {"commodity": "Wheat", "state": "Uttar Pradesh", "market": "Agra APMC"},
        )
        self.assertEqual(wheat_resp.status_code, 200)
        wdata = wheat_resp.json()
        self.assertEqual(wdata["prediction_mode"], "LIGHTGBM_ML")
        self.assertFalse(wdata["is_demo_forecast"])

        onion_resp = self.client.get(
            reverse("api_forecast"),
            {"commodity": "Onion", "state": "Maharashtra", "market": "Pune APMC"},
        )
        self.assertEqual(onion_resp.status_code, 200)
        self.assertEqual(onion_resp.json()["prediction_mode"], "DEMO_BASELINE")
        self.assertTrue(onion_resp.json()["is_demo_forecast"])

    def test_mandi_comparison_and_validation(self):
        resp = self.client.get(
            reverse("api_compare_mandis"),
            {"commodity": "Onion", "quantity": "50"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["is_demo_prices"])
        self.assertTrue(data["transport_is_demo"])
        self.assertEqual(data["best_mandi"]["market"], "Pune APMC")

        bad = self.client.get(reverse("api_compare_mandis"), {"commodity": "Onion", "quantity": "-5"})
        self.assertEqual(bad.status_code, 400)

        custom_rate = self.client.get(
            reverse("api_compare_mandis"),
            {"commodity": "Onion", "quantity": "50", "transport_rate": "0.0"},
        )
        self.assertEqual(custom_rate.status_code, 200)
        self.assertEqual(custom_rate.json()["best_mandi"]["transport_cost"], 0.0)

    def test_sell_optimization_endpoint(self):
        resp = self.client.post(
            reverse("api_optimize_sell"),
            data=json.dumps(
                {
                    "commodity": "Soyabean",
                    "quantity": 100,
                    "current_price": 7000,
                    "expected_price": 7300,
                    "storage_cost": 1000,
                    "transport_cost": 1500,
                }
            ),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["sell_now_net"], 698500.0)
        self.assertEqual(data["wait_sell_net"], 727500.0)
        self.assertEqual(data["break_even_price"], 7010.0)

        bad_opt = self.client.post(
            reverse("api_optimize_sell"),
            data=json.dumps({"commodity": "Soyabean", "quantity": -10}),
            content_type="application/json",
        )
        self.assertEqual(bad_opt.status_code, 400)

    def test_lightgbm_pipeline_executes_with_sufficient_history(self):
        start = date(2026, 1, 1)
        rows = [
            {"arrival_date": start + timedelta(days=i), "modal_price": 4500.0 + (i % 7) * 20}
            for i in range(45)
        ]
        result = train_and_forecast_lightgbm(pd.DataFrame(rows), horizon_days=7)
        self.assertEqual(len(result["future_points"]), 7)
