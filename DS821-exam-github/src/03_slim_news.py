"""
Step 03: Read the 5.7 GB news file in chunks and keep only what we need.

Course link: L2 s. 29 (clean lightly: the original headline is kept for the
models), L1 s. 27-28.

Input:  data/raw/Stock_news/All_external.csv
Output: data/interim/news_slim.parquet  (date, ticker, title, publisher, url)
        outputs/03_slim_news_log.json

Why: the raw file also holds full article texts and four summaries per row,
which we do not use. Reading only five columns in chunks keeps memory low
(it runs on a laptop), and the slim Parquet file is small enough to upload
to Google Drive for the GPU steps.

Filters applied here (all documented in the log):
  - rows with no date, ticker or title
  - dates outside config.START_DATE to config.END_DATE

Run:  python src/03_slim_news.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
from text_utils import resolve_columns, write_log

CHUNK_ROWS = 500_000

SCHEMA = pa.schema([
    ("date_raw", pa.string()),
    ("datetime_utc", pa.timestamp("ns", tz="UTC")),
    ("ticker", pa.string()),
    ("title", pa.string()),
    ("publisher", pa.string()),
    ("url", pa.string()),
])


def slim_chunk(chunk, cols):
    """Rename to our column names, parse dates and drop unusable rows."""
    out = pd.DataFrame({
        "date_raw": chunk[cols["date"]].astype("string"),
        "ticker": chunk[cols["ticker"]].astype("string").str.strip().str.upper(),
        "title": chunk[cols["title"]].astype("string").str.strip(),
        "publisher": chunk[cols["publisher"]].astype("string") if "publisher" in cols else pd.NA,
        "url": chunk[cols["url"]].astype("string") if "url" in cols else pd.NA,
    })
    # Dates without a time zone are read as UTC. Step 02 tells you whether that holds.
    out["datetime_utc"] = pd.to_datetime(out["date_raw"], utc=True, errors="coerce", format="mixed")
    n_in = len(out)
    out = out.dropna(subset=["datetime_utc", "ticker", "title"])
    out = out[(out["ticker"] != "") & (out["title"] != "")]
    n_missing = n_in - len(out)
    in_period = (out["datetime_utc"] >= pd.Timestamp(config.START_DATE, tz="UTC")) & \
                (out["datetime_utc"] < pd.Timestamp(config.END_DATE, tz="UTC") + pd.Timedelta(days=1))
    n_outside = int((~in_period).sum())
    out = out[in_period]
    return out[[f.name for f in SCHEMA]], n_missing, n_outside


def main():
    header = pd.read_csv(config.NEWS_CSV, nrows=0).columns
    cols = resolve_columns(header, config.NEWS_COLUMNS)
    print(f"Using columns: {cols}")

    out_path = config.INTERIM_DIR / "news_slim.parquet"
    totals = {"rows_read": 0, "dropped_missing": 0, "dropped_outside_period": 0, "rows_kept": 0}

    writer = pq.ParquetWriter(out_path, SCHEMA)
    reader = pd.read_csv(config.NEWS_CSV, usecols=list(cols.values()), chunksize=CHUNK_ROWS,
                         dtype=str, on_bad_lines="skip")
    for i, chunk in enumerate(reader, start=1):
        slim, n_missing, n_outside = slim_chunk(chunk, cols)
        writer.write_table(pa.Table.from_pandas(slim, schema=SCHEMA, preserve_index=False))
        totals["rows_read"] += len(chunk)
        totals["dropped_missing"] += n_missing
        totals["dropped_outside_period"] += n_outside
        totals["rows_kept"] += len(slim)
        print(f"  chunk {i}: read {totals['rows_read']:,} rows, kept {totals['rows_kept']:,}")
    writer.close()

    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")
    write_log(config.OUTPUT_DIR / "03_slim_news_log.json",
              {"columns_used": cols, "period": [config.START_DATE, config.END_DATE], **totals})


if __name__ == "__main__":
    main()
