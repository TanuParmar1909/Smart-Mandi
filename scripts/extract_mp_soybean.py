"""
Extract genuine Madhya Pradesh Soybean/Soyabean daily mandi price records
from Hugging Face (sainath017/mandi-india-daily-prices-2001-2026) using
DuckDB httpfs selective Parquet querying.

Does NOT modify db.sqlite3 or any existing raw data files.
"""

from __future__ import annotations

from pathlib import Path
import time

import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_PARQUET = OUT_DIR / "mp_soyabean_historical_2001_2026.parquet"
OUT_CSV = OUT_DIR / "mp_soyabean_historical_2001_2026.csv"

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

    frames: list[pd.DataFrame] = []
    t_start = time.time()

    for year in range(2001, 2027):
        url = HF_URL_TEMPLATE.format(year=year)
        t0 = time.time()
        query = """
            SELECT
                State,
                District,
                Market,
                Commodity,
                Variety,
                Grade,
                Arrival_Date,
                Min_Price,
                Max_Price,
                Modal_Price
            FROM read_parquet(?)
            WHERE lower(State) LIKE '%madhya%'
              AND lower(Commodity) LIKE '%soy%'
        """
        df_year = None
        for attempt in range(3):
            try:
                df_year = con.execute(query, [url]).df()
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"[{year}] FAILED after 3 attempts: {exc}")
                else:
                    time.sleep(2 * (attempt + 1))

        if df_year is not None and not df_year.empty:
            print(f"[{year}] rows={len(df_year):,} ({time.time() - t0:.1f}s)")
            frames.append(df_year)
        else:
            print(f"[{year}] rows=0 ({time.time() - t0:.1f}s)")

    if not frames:
        raise RuntimeError("No Madhya Pradesh Soybean/Soyabean records extracted.")

    raw_df = pd.concat(frames, ignore_index=True)
    raw_count = len(raw_df)
    print(f"\nTotal raw extracted in {time.time() - t_start:.1f}s: {raw_count:,}")
    print("Unique State values before clean:", raw_df["State"].dropna().unique().tolist())
    print("Unique Commodity values before clean:", raw_df["Commodity"].dropna().unique().tolist())

    # Normalize text columns & naming
    df = raw_df.copy()
    for col in ["State", "District", "Market", "Commodity", "Variety", "Grade"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["State"] = "Madhya Pradesh"
    df["Commodity"] = "Soyabean"
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce").dt.date

    for pcol in ["Min_Price", "Max_Price", "Modal_Price"]:
        df[pcol] = pd.to_numeric(df[pcol], errors="coerce")

    # Remove invalid dates and invalid modal prices (<= 0 or NaN)
    before_valid = len(df)
    df = df.dropna(subset=["Arrival_Date", "Modal_Price"])
    df = df[df["Modal_Price"] > 0]
    df = df[(df["Market"] != "") & (df["District"] != "")]
    invalid_removed = before_valid - len(df)

    # Deduplicate exact records
    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["Arrival_Date", "State", "District", "Market", "Commodity", "Variety", "Grade", "Modal_Price"]
    ).sort_values(["Arrival_Date", "District", "Market", "Variety", "Grade"]).reset_index(drop=True)
    dups_removed = before_dedup - len(df)

    # Save cleaned dataset separately (required 6 columns + Variety/Grade/Min/Max)
    df.to_parquet(OUT_PARQUET, index=False)
    df.to_csv(OUT_CSV, index=False)

    print(f"Invalid rows removed: {invalid_removed:,}")
    print(f"Duplicate rows removed: {dups_removed:,}")
    print(f"Final cleaned records: {len(df):,}")
    print(f"Unique dates: {df['Arrival_Date'].nunique():,}")
    print(f"Unique districts: {df['District'].nunique():,}")
    print(f"Unique markets: {df['Market'].nunique():,}")
    print(f"Date range: {df['Arrival_Date'].min()} to {df['Arrival_Date'].max()}")
    print(
        "Modal_Price summary:",
        df["Modal_Price"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
    )
    print(f"Saved Parquet: {OUT_PARQUET}")
    print(f"Saved CSV: {OUT_CSV}")


if __name__ == "__main__":
    main()
