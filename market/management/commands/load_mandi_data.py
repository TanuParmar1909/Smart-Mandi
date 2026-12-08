import csv
import json
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import transaction

from market.models import MandiPriceRecord, StateMonthlySummary


def _parse_float(value):
    if value is None:
        return None
    text = str(value).strip().rstrip("%")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        return None


class Command(BaseCommand):
    help = "Load existing AGMARKNET JSON and CSV datasets into SQLite."

    def handle(self, *args, **options):
        base_dir = Path(settings.BASE_DIR)
        json_path = base_dir / "data" / "raw" / "agmarknet" / "mandi_new.json"
        monthly_csv_path = (
            base_dir
            / "data"
            / "raw"
            / "agmarknet"
            / "Statewise_Wholesale_Prices_Monthly_Analysis_Report_27-11-2026_12-38-55_AM.csv"
        )
        sample_csv_path = base_dir / "data" / "raw" / "agmarknet" / "soybean_prices.csv"

        loaded_snapshot = 0
        if json_path.exists():
            loaded_snapshot = self._load_agmarknet_json(json_path)

        loaded_monthly = 0
        if monthly_csv_path.exists():
            loaded_monthly = self._load_state_monthly_csv(monthly_csv_path)

        loaded_sample = 0
        if sample_csv_path.exists():
            loaded_sample = self._load_sample_csv(sample_csv_path)

        self.stdout.write(
            self.style.SUCCESS(
                f"Ingestion complete: {loaded_snapshot} AGMARKNET snapshot rows, "
                f"{loaded_monthly} state monthly rows, {loaded_sample} labelled sample rows."
            )
        )

    @transaction.atomic
    def _load_agmarknet_json(self, json_path: Path) -> int:
        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        records = payload.get("records", [])
        to_create = []
        seen = set()

        for row in records:
            raw_date = str(row.get("arrival_date", "")).strip()
            if not raw_date:
                continue
            arrival_date = datetime.strptime(raw_date, "%d/%m/%Y").date()
            state = str(row.get("state", "")).strip()
            district = str(row.get("district", "")).strip()
            market = str(row.get("market", "")).strip()
            commodity = str(row.get("commodity", "")).strip()
            variety = str(row.get("variety", "")).strip()
            grade = str(row.get("grade", "")).strip()
            min_price = _parse_float(row.get("min_price"))
            max_price = _parse_float(row.get("max_price"))
            modal_price = _parse_float(row.get("modal_price"))

            if not (state and market and commodity) or modal_price is None:
                continue

            key = (arrival_date, state, district, market, commodity, variety, grade, False)
            if key in seen:
                continue
            seen.add(key)

            to_create.append(
                MandiPriceRecord(
                    arrival_date=arrival_date,
                    state=state,
                    district=district,
                    market=market,
                    commodity=commodity,
                    variety=variety,
                    grade=grade,
                    min_price=min_price if min_price is not None else modal_price,
                    max_price=max_price if max_price is not None else modal_price,
                    modal_price=modal_price,
                    source="agmarknet_snapshot_2026_12_06",
                    is_demo=False,
                )
            )

        MandiPriceRecord.objects.bulk_create(to_create, ignore_conflicts=True, batch_size=1000)
        return len(to_create)

    @transaction.atomic
    def _load_state_monthly_csv(self, csv_path: Path) -> int:
        count = 0
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            rows = list(reader)

        # Row 0 is title banner, row 1 is header, data starts at row 2 until blank/Note/Average
        for row in rows[2:]:
            if not row or not row[0].strip():
                continue
            state_name = row[0].strip()
            if state_name.lower() in ("average", "note:") or state_name.startswith(
                ("Weighted ", "Change ")
            ):
                continue
            if len(row) < 6:
                continue

            StateMonthlySummary.objects.update_or_create(
                state=state_name,
                defaults={
                    "commodity": "Soyabean",
                    "price_nov_2026": _parse_float(row[1]),
                    "price_oct_2026": _parse_float(row[2]),
                    "price_nov_2025": _parse_float(row[3]),
                    "mom_change_pct": _parse_float(row[4]),
                    "yoy_change_pct": _parse_float(row[5]),
                    "source": "agmarknet_monthly_report_2026_11",
                },
            )
            count += 1
        return count

    @transaction.atomic
    def _load_sample_csv(self, csv_path: Path) -> int:
        to_create = []
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                arrival_date = datetime.strptime(row["Date"].strip(), "%Y-%m-%d").date()
                modal_price = _parse_float(row.get("Modal_Price"))
                if modal_price is None:
                    continue
                to_create.append(
                    MandiPriceRecord(
                        arrival_date=arrival_date,
                        state="Madhya Pradesh",
                        district="Barwani",
                        market=row.get("Mandi", "").strip(),
                        commodity=row.get("Crop", "").strip(),
                        variety="Sample",
                        grade="FAQ",
                        min_price=modal_price,
                        max_price=modal_price,
                        modal_price=modal_price,
                        source="sample_soybean_csv_demo",
                        is_demo=True,
                    )
                )
        MandiPriceRecord.objects.bulk_create(to_create, ignore_conflicts=True)
        return len(to_create)
