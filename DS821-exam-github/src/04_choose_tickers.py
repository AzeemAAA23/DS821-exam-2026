"""
Step 04: Choose the tickers to study, and extract their prices.

Course link: L6 s. 22 and coding challenge 6 (report what was not linked and
why), coding challenge 5 (SPY as market benchmark; survivorship bias).

Input:  data/interim/news_slim.parquet
        data/raw/Stock_price/full_history.zip
Output: outputs/04_ticker_counts.csv      (every ticker: coverage and price availability)
        outputs/04_passed_over.csv        (tickers with more news that were not chosen, and why)
        data/interim/tickers.json         (the chosen tickers)
        data/interim/prices.parquet       (daily prices for the chosen tickers)
        data/interim/prices_market.parquet (market benchmark, if the archive has one)
        outputs/04_choose_tickers_log.json

Rule (the reasons are given in the report): the config.N_TICKERS tickers with the most
headlines that (a) are firms, not funds (config.EXCLUDE_TICKERS), (b) have a
price file that covers at least config.MIN_PRICE_COVERAGE of their news dates
(a reused ticker fails this), and (c) have news in at least 80 % of the
calendar years in the period. Many headlines per firm gives power for the return
analysis; coverage across years keeps the sample comparable over time.
Set config.MANUAL_TICKERS to override.

Known bias: survivorship. Tickers with price files up to 2020 are
firms that still existed, so failed firms are under-represented.

Run:  python src/04_choose_tickers.py
"""

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from text_utils import write_log

MIN_YEAR_SHARE = 0.8

DATE_CANDIDATES = ["date", "Date", "timestamp"]


def price_members(zip_path):
    """Map ticker -> CSV file name inside the price archive (file stem = ticker)."""
    with zipfile.ZipFile(zip_path) as z:
        return {Path(n).stem.upper(): n for n in z.namelist()
                if n.lower().endswith(".csv") and not n.startswith("__MACOSX")   # skip Mac junk files
                and not Path(n).name.startswith("._")}


def read_prices(zip_path, member, ticker):
    """Read one ticker's price CSV and standardise the column names."""
    with zipfile.ZipFile(zip_path) as z:
        df = pd.read_csv(z.open(member))
    date_col = next(c for c in df.columns if c in DATE_CANDIDATES)
    df = df.rename(columns={date_col: "date"})
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df["ticker"] = ticker
    return df.dropna(subset=["date"])


def main():
    news = pd.read_parquet(config.INTERIM_DIR / "news_slim.parquet", columns=["ticker", "datetime_utc"])
    news["year"] = news["datetime_utc"].dt.year
    n_years = news["year"].nunique()

    counts = (news.groupby("ticker")
              .agg(n_headlines=("year", "size"), n_years=("year", "nunique"),
                   first=("datetime_utc", "min"), last=("datetime_utc", "max"))
              .sort_values("n_headlines", ascending=False))
    members = price_members(config.PRICE_ZIP)
    counts["has_prices"] = counts.index.isin(list(members))
    counts["covers_years"] = counts["n_years"] >= MIN_YEAR_SHARE * n_years
    counts.to_csv(config.OUTPUT_DIR / "04_ticker_counts.csv")

    # Walk down the list by number of headlines and keep a ticker only if it passes
    # every check. The price check reads the ticker's price file, so it is done
    # only for candidates, one at a time.
    news["date"] = news["datetime_utc"].dt.tz_localize(None).dt.normalize()
    dates_by_ticker = news.groupby("ticker")["date"]
    candidates = list(config.MANUAL_TICKERS) if config.MANUAL_TICKERS else counts.index.tolist()
    chosen, price_frames, reasons, coverage = [], [], {}, {}
    for t in candidates:
        if len(chosen) == config.N_TICKERS:
            break
        if t in config.EXCLUDE_TICKERS and not config.MANUAL_TICKERS:
            reasons[t] = "fund (EXCLUDE_TICKERS)"
            continue
        if t not in members:
            reasons[t] = "no price file" if counts.loc[t, "covers_years"] else "no price file and too few years"
            continue
        if not counts.loc[t, "covers_years"] and not config.MANUAL_TICKERS:
            reasons[t] = f"news in < {MIN_YEAR_SHARE:.0%} of years"
            continue
        px = read_prices(config.PRICE_ZIP, members[t], t)
        d = dates_by_ticker.get_group(t)
        coverage[t] = float(d.between(px["date"].min(), px["date"].max()).mean())
        if coverage[t] < config.MIN_PRICE_COVERAGE:
            reasons[t] = (f"prices cover only {coverage[t]:.0%} of its news "
                          f"(prices {px['date'].min():%Y-%m} to {px['date'].max():%Y-%m})")
            continue
        chosen.append(t)
        price_frames.append(px)
    print(f"Chosen tickers ({len(chosen)}): {chosen}")

    # What fell out, and why (Lecture 6: report what you lost): every ticker with
    # more headlines than the last chosen one that was not chosen.
    passed = counts.loc[list(reasons)].copy()
    passed["reason"] = pd.Series(reasons)
    passed[["n_headlines", "n_years", "has_prices", "covers_years", "reason"]].to_csv(
        config.OUTPUT_DIR / "04_passed_over.csv")
    if len(passed):
        print(f"Passed over despite more headlines ({len(passed)}):")
        print(passed[["n_headlines", "n_years", "reason"]].to_string())
    print("Check the chosen list by eye: any fund (ETF) left? Add it to config.EXCLUDE_TICKERS and rerun.")
    print("Next: fill in config.COMPANY_NAMES for these tickers before step 05.")
    (config.INTERIM_DIR / "tickers.json").write_text(json.dumps(chosen, indent=2))

    prices = pd.concat(price_frames, ignore_index=True)
    prices.to_parquet(config.INTERIM_DIR / "prices.parquet", index=False)
    print(f"Prices: {len(prices):,} rows, columns {list(prices.columns)}")

    # Market benchmark for abnormal returns, if the archive has one
    market = next((m for m in config.MARKET_PROXIES if m in members), None)
    if market:
        read_prices(config.PRICE_ZIP, members[market], market).to_parquet(
            config.INTERIM_DIR / "prices_market.parquet", index=False)
        print(f"Market benchmark: {market} (saved to prices_market.parquet)")
    else:
        print(f"No market benchmark among {config.MARKET_PROXIES} in the archive. "
              "Download ^GSPC or SPY with yfinance in the return step.")

    write_log(config.OUTPUT_DIR / "04_choose_tickers_log.json", {
        "rule": (f"top {config.N_TICKERS} by headlines, not a fund, with a price file covering "
                 f">= {config.MIN_PRICE_COVERAGE:.0%} of its news dates, news in >= {MIN_YEAR_SHARE:.0%} of years"),
        "tickers_in_news": int(len(counts)),
        "tickers_with_prices": int(counts["has_prices"].sum()),
        "chosen": chosen,
        "headlines_in_chosen": int(counts.loc[chosen, "n_headlines"].sum()),
        "share_of_all_headlines": round(float(counts.loc[chosen, "n_headlines"].sum() / len(news)), 4),
        "passed_over": passed["reason"].value_counts().to_dict(),
        "headlines_passed_over": int(passed["n_headlines"].sum()),
        "price_coverage_chosen": {t: round(coverage[t], 3) for t in chosen if t in coverage},
        "price_rows": int(len(prices)),
        "market_benchmark": market,
    })


if __name__ == "__main__":
    main()
