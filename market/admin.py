from django.contrib import admin

from .models import MandiPriceRecord, StateMonthlySummary


@admin.register(MandiPriceRecord)
class MandiPriceRecordAdmin(admin.ModelAdmin):
    list_display = (
        "arrival_date",
        "commodity",
        "state",
        "district",
        "market",
        "modal_price",
        "min_price",
        "max_price",
        "is_demo",
    )
    list_filter = ("state", "commodity", "arrival_date", "is_demo")
    search_fields = ("market", "district", "commodity", "state")


@admin.register(StateMonthlySummary)
class StateMonthlySummaryAdmin(admin.ModelAdmin):
    list_display = ("state", "commodity", "price_nov_2026", "price_oct_2026", "price_nov_2025", "mom_change_pct")
    search_fields = ("state", "commodity")
