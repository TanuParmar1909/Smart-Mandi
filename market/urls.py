from django.urls import path

from . import views

urlpatterns = [
    path("", views.home_view, name="home"),
    path("dashboard/", views.dashboard_view, name="dashboard"),
    path("price-forecast/", views.price_forecast_view, name="price_forecast"),
    path("mandi-comparison/", views.mandi_comparison_view, name="mandi_comparison"),
    path("sell-optimization/", views.sell_optimization_view, name="sell_optimization"),
    # API endpoints
    path("api/health/", views.api_health, name="api_health"),
    path("api/metadata/", views.api_metadata, name="api_metadata"),
    path("api/dashboard/", views.api_dashboard, name="api_dashboard"),
    path("api/forecast/", views.api_forecast, name="api_forecast"),
    path("api/compare-mandis/", views.api_compare_mandis, name="api_compare_mandis"),
    path("api/optimize-sell/", views.api_optimize_sell, name="api_optimize_sell"),
]
