"""
Extract genuine multi-state, multi-mandi daily records (2018-2026) for 8 major
AGMARKNET commodities across India from Hugging Face Parquet files using DuckDB httpfs.

Saves one clean daily-aggregated Parquet file per commodity under:
  data/processed/commodities/<slug>.parquet

Does NOT modify db.sqlite3 or any existing raw/processed files.
"""

from __future__ import annotations

from pathlib import Path
import time

import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data" / "processed" / "commodities"

TARGET_COMMODITIES = {
    "Soyabean": "soyabean",
    "Wheat": "wheat",
    "Onion": "onion",
    "Potato": "potato",
    "Tomato": "tomato",
    "Cotton": "cotton",
    "Mustard": "mustard",
    "Maize": "maize",
}

HF_URL_TEMPLATE = (
    "https://huggingface.co/datasets/sainath017/mandi-india-daily-prices-2001-2026"
    "/resolve/main/data/mandi_daily_by_year/mandi_daily_{year}.parquet"
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.execute("LOAD httpfs;")
    except duckdb.Error:
        con.execute("INSTALL httpfs; LOAD httpfs;")

    yearly_frames: list[pd.DataFrame] = []
    t_start = time.time()
    comm_list = list(TARGET_COMMODITIES.keys())
    placeholders = ", ".join(["?"] * len(comm_list))

    for year in range(2018, 2027):
        url = HF_URL_TEMPLATE.format(year=year)
        t0 = time.time()
        query = f"""
            SELECT
                trim(State) AS State,
                trim(District) AS District,
                trim(regexp_replace(trim(Market), '\\s+APMC$', '', 'i')) AS Market_Clean,
                trim(Commodity) AS Commodity,
                Arrival_Date,
                MEDIAN(Min_Price) AS Min_Price,
                MEDIAN(Max_Price) AS Max_Price,
                MEDIAN(Modal_Price) AS Modal_Price
            FROM read_parquet(?)
            WHERE Commodity IN ({placeholders})
              AND Modal_Price IS NOT NULL
              AND Modal_Price > 0
              AND Arrival_Date IS NOT NULL
              AND trim(State) <> ''
              AND trim(Market) <> ''
            GROUP BY 1, 2, 3, 4, 5
        """
        df_year = None
        for attempt in range(3):
            try:
                df_year = con.execute(query, [url, *comm_list]).df()
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"[{year}] FAILED: {exc}")
                else:
                    time.sleep(2 * (attempt + 1))

        if df_year is not None and not df_year.empty:
            print(f"[{year}] aggregated rows={len(df_year):,} ({time.time() - t0:.1f}s)")
            yearly_frames.append(df_year)

    if not yearly_frames:
        raise RuntimeError("No records extracted.")

    all_df = pd.concat(yearly_frames, ignore_index=True)
    all_df["Arrival_Date"] = pd.to_datetime(all_df["Arrival_Date"]).dt.date

    # Normalize known state spelling variants gently to match SQLite snapshot
    state_map = {
        "Chhattisgarh": "Chattisgarh",
        "Kerala": "Keralam",
    }
    all_df["State"] = all_df["State"].replace(state_map)

    summary = []
    for comm, slug in TARGET_COMMODITIES.items():
        cdf = (
            all_df[all_df["Commodity"] == comm]
            .drop_duplicates(subset=["State", "Market_Clean", "Arrival_Date"])
            .sort_values(["State", "Market_Clean", "Arrival_Date"])
            .reset_index(drop=True)
        )
        out_path = OUT_DIR / f"{slug}.parquet"
        cdf.to_parquet(out_path, index=False)
        info = {
            "commodity": comm,
            "rows": len(cdf),
            "states": int(cdf["State"].nunique()),
            "markets": int(cdf["Market_Clean"].nunique()),
            "dates": int(cdf["Arrival_Date"].nunique()),
            "min_date": str(cdf["Arrival_Date"].min()),
            "max_date": str(cdf["Arrival_Date"].max()),
        }
        summary.append(info)
        print(f"Saved {out_path.name}: {info}")

    print(f"\nTotal extraction elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
