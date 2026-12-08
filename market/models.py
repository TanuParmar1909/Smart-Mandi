from django.db import models


class MandiPriceRecord(models.Model):
    """Daily wholesale mandi price record (official AGMARKNET or clearly marked demo)."""

    arrival_date = models.DateField(db_index=True)
    state = models.CharField(max_length=100, db_index=True)
    district = models.CharField(max_length=120, db_index=True)
    market = models.CharField(max_length=150, db_index=True)
    commodity = models.CharField(max_length=150, db_index=True)
    variety = models.CharField(max_length=120, blank=True, default="")
    grade = models.CharField(max_length=80, blank=True, default="")
    min_price = models.FloatField()
    max_price = models.FloatField()
    modal_price = models.FloatField()
    source = models.CharField(max_length=80, default="agmarknet_snapshot")
    is_demo = models.BooleanField(default=False, db_index=True)

    class Meta:
        ordering = ["-arrival_date", "state", "market", "commodity"]
        indexes = [
            models.Index(fields=["commodity", "state", "arrival_date"]),
            models.Index(fields=["commodity", "market", "arrival_date"]),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=[
                    "arrival_date",
                    "state",
                    "district",
                    "market",
                    "commodity",
                    "variety",
                    "grade",
                    "is_demo",
                ],
                name="unique_mandi_price_entry",
            )
        ]

    def __str__(self) -> str:
        return f"{self.commodity} | {self.market}, {self.state} ({self.arrival_date}): ₹{self.modal_price}"


class StateMonthlySummary(models.Model):
    """State-wise monthly wholesale price analysis summary from AGMARKNET CSV."""

    commodity = models.CharField(max_length=120, default="Soyabean", db_index=True)
    state = models.CharField(max_length=100, unique=True)
    price_nov_2026 = models.FloatField(null=True, blank=True)
    price_oct_2026 = models.FloatField(null=True, blank=True)
    price_nov_2025 = models.FloatField(null=True, blank=True)
    mom_change_pct = models.FloatField(null=True, blank=True)
    yoy_change_pct = models.FloatField(null=True, blank=True)
    source = models.CharField(max_length=120, default="agmarknet_monthly_report")

    class Meta:
        ordering = ["state"]

    def __str__(self) -> str:
        return f"{self.state} ({self.commodity}) - Nov 2026: {self.price_nov_2026}"
