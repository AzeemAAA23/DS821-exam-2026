"""
Step 02: Look at the raw news file before deciding anything.

Course link: L4 s. 40 (timing: start the clock when the article is public, so the
timestamps are inspected before anything else), L2 s. 13 (encoding).

Input:  data/raw/Stock_news/All_external.csv
Output: outputs/02_inspect_report.txt

Answers the questions the next steps depend on:
  - Which columns are there, and does config.NEWS_COLUMNS match them?
  - What does the date column look like? Does it have a time of day?
    Does it carry a time zone (e.g. "UTC")? (Needed for the before/after-close
    split and for matching news to the right trading day.)
  - Which price files are in the price archive, and what columns do they have?

Reads only the first rows, so it runs in seconds.

Run:  python src/02_inspect_news.py
"""

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from text_utils import resolve_columns

N_ROWS = 20_000  # enough to see the format, small enough to be instant


def main():
    lines = []

    def say(text=""):
        print(text)
        lines.append(str(text))

    head = pd.read_csv(config.NEWS_CSV, nrows=N_ROWS)
    say(f"File: {config.NEWS_CSV}")
    say(f"Columns: {list(head.columns)}")
    cols = resolve_columns(head.columns, config.NEWS_COLUMNS)
    say(f"Column mapping used by the scripts: {cols}")
    say()
    say("First 5 rows (date, ticker, title):")
    say(head[[cols["date"], cols["ticker"], cols["title"]]].head().to_string())

    # --- The date column ---
    raw = head[cols["date"]].dropna().astype(str)
    say()
    say(f"Examples of raw date values: {raw.sample(min(8, len(raw)), random_state=1).tolist()}")
    say(f"Share with a time zone suffix 'UTC': {raw.str.contains('UTC').mean():.1%}")
    parsed = pd.to_datetime(raw, utc=True, errors="coerce", format="mixed")
    say(f"Share that could not be parsed: {parsed.isna().mean():.1%}")
    has_time = (parsed.dt.hour != 0) | (parsed.dt.minute != 0) | (parsed.dt.second != 0)
    say(f"Share with a time of day other than 00:00:00: {has_time.mean():.1%}")
    say("Hour of day (UTC) distribution, share of rows:")
    say(parsed.dt.hour.value_counts(normalize=True).sort_index().round(3).to_string())
    say("If most news falls between 13 and 21 UTC, the times are probably UTC")
    say("(US trading hours are 14:30-21:00 UTC). If they cluster around 9-16,")
    say("they may be New York time.")

    # --- Price archive ---
    if config.PRICE_ZIP.exists():
        with zipfile.ZipFile(config.PRICE_ZIP) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            say()
            say(f"Price archive: {len(names)} CSV files, e.g. {names[:5]}")
            if names:
                example = pd.read_csv(z.open(names[0]), nrows=5)
                say(f"Columns in {names[0]}: {list(example.columns)}")
                say(example.to_string())
    else:
        say(f"\nPrice archive not found at {config.PRICE_ZIP} (run step 01).")

    out = config.OUTPUT_DIR / "02_inspect_report.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
