"""
Step 05: Keep the chosen tickers, remove duplicates, and add market-time fields.

Course link: L6 s. 5, 9, 14 and 20-23 (blocking, false positives vs negatives,
hand check of pairs), L2 s. 13 (Unicode normalisation), coding challenge 6
(ticker-name dictionary), L4 s. 40 (timing).

Input:  data/interim/news_slim.parquet, data/interim/tickers.json
Output: data/processed/news_clean.parquet
        outputs/05_near_dup_examples.csv  (pairs to check by eye)
        outputs/05_clean_dedup_log.json

Duplicates matter for three reasons:
  1. Leakage: a near-identical headline in both training and test data makes
     a model look better than it is.
  2. Timing: only the first version of a story is news. Later copies are
     already in the price (EMH, Lectures 1 and 7). So we keep the earliest.
  3. Double counting: ten copies of one story would count as ten observations
     in the return analysis and inflate t-statistics.

Method (record linking, Lecture 6):
  a) Exact duplicates after light normalisation (lowercase, no punctuation),
     within the same ticker and a window of config.NEAR_DUP_WINDOW_DAYS days.
     The same text much later (templates such as "Notable option activity: X")
     is a new event and is kept.
  b) Near-duplicates (optional, --no-near-dups to skip): BLOCK on ticker and a
     time window of config.NEAR_DUP_WINDOW_DAYS days, then compare all pairs in
     the block with word Jaccard similarity >= config.NEAR_DUP_JACCARD.
     A pair also needs compatible numbers, weekdays and months (text_utils.
     key_tokens): "52-week low, August 8th" and "... August 9th" share almost
     all words but are different stories. Added after a hand check of 50 pairs
     (37 of 50 were true duplicates without it; 15 Dec 2026).
     Blocking keeps the comparisons few, so MinHash/LSH is not needed at this
     sample size. LSH would be the tool for the full multi-million-row file.

Link check: mentions_firm is True if the headline names its firm (ticker or a
name from config.COMPANY_NAMES). Nothing is dropped; the share goes in the log
and the flag can be used later as a robustness check.

Market time: a headline with a real time of day (and config.USE_TIME_OF_DAY True)
gets its New York time and a flag for whether it came after the 16:00 close
(then the earliest tradable return is the next day's).
Headlines with a date but no time of day (in FNSPID: exactly 00:00:00 UTC), or
all headlines if config.USE_TIME_OF_DAY is False, cannot be placed before or after the
close. They keep their calendar date and are flagged after_close = True, the
conservative choice: we never assume we could have traded on them the same day.

Hand check (Lecture 6: always validate a sample): I read the 50 pairs in
outputs/05_near_dup_examples.csv and counted how many really are the same story.
That share is the precision of the duplicate rule, given in the report.

Run:  python src/05_clean_dedup.py            (with near-duplicates)
      python src/05_clean_dedup.py --no-near-dups
"""

import json
import re
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config
from text_utils import jaccard, key_tokens, keys_compatible, normalize_title, word_set, write_log


def mentions_firm(df):
    """True if the normalised headline contains the ticker or one of the firm's
    names from config.COMPANY_NAMES, as whole words. A check of the FNSPID
    ticker link, not a filter (Lecture 6: validate the link)."""
    names = {t: [t.lower()] + [n.lower() for n in config.COMPANY_NAMES.get(t, [])]
             for t in df["ticker"].unique()}
    patterns = {t: re.compile(r"\b(" + "|".join(re.escape(n) for n in ns) + r")\b")
                for t, ns in names.items()}
    return np.array([bool(patterns[t].search(x)) for t, x in zip(df["ticker"], df["title_norm"])])


def find_exact_duplicates(df):
    """Mark rows whose normalised title repeats a kept row of the same ticker
    less than WINDOW days earlier. `df` must be sorted by ticker and time."""
    window = pd.Timedelta(days=config.NEAR_DUP_WINDOW_DAYS)
    is_dup = np.zeros(len(df), dtype=bool)
    repeated = df.duplicated(["ticker", "title_norm"], keep=False)
    for _, group in df[repeated].groupby(["ticker", "title_norm"], sort=False):
        last_kept = None
        for pos, t in zip(group.index, group["datetime_utc"]):
            if last_kept is not None and t - last_kept <= window:
                is_dup[pos] = True
            else:
                last_kept = t
    return is_dup


def find_near_duplicates(df):
    """Return the index of the row each near-duplicate repeats (or -1).

    `df` must be sorted by ticker and time. Within a ticker, each headline is
    compared with the kept headlines of the previous WINDOW days only.
    """
    window = np.timedelta64(config.NEAR_DUP_WINDOW_DAYS, "D")
    dup_of = np.full(len(df), -1, dtype=np.int64)
    times = df["datetime_utc"].to_numpy()
    sets = [word_set(t) for t in df["title_norm"]]
    keys = [key_tokens(t) for t in df["title_norm"]]
    tickers = df["ticker"].to_numpy()

    kept = deque()  # positions of kept headlines in the current window
    for i in range(len(df)):
        if i > 0 and tickers[i] != tickers[i - 1]:
            kept.clear()                       # new block: new ticker
        while kept and times[i] - times[kept[0]] > window:
            kept.popleft()                     # slide the time window
        match = next((j for j in kept if jaccard(sets[i], sets[j]) >= config.NEAR_DUP_JACCARD
                      and keys_compatible(keys[i], keys[j])), None)
        if match is None:
            kept.append(i)
        else:
            dup_of[i] = match
    return dup_of


def main(near_dups=True):
    tickers = json.loads((config.INTERIM_DIR / "tickers.json").read_text())
    missing = [t for t in tickers if t not in config.COMPANY_NAMES]
    if missing:
        print(f"Note: no names in config.COMPANY_NAMES for {missing}. "
              "mentions_firm then only looks for the ticker itself.")
    slim = config.INTERIM_DIR / "news_slim.parquet"
    log = {"rows_all_tickers": pq.ParquetFile(slim).metadata.num_rows}

    # Read only the chosen tickers: the full file can be too big for memory
    df = pd.read_parquet(slim, filters=[("ticker", "in", tickers)])
    log["rows_chosen_tickers"] = len(df)

    df["title_norm"] = df["title"].map(normalize_title)
    df["mentions_firm"] = mentions_firm(df)
    short = df["title_norm"].str.split().str.len() < config.MIN_TITLE_WORDS
    log["dropped_short_titles"] = int(short.sum())
    df = df[~short]

    # a) exact duplicates within the time window: keep the earliest copy
    df = df.sort_values(["ticker", "datetime_utc"]).reset_index(drop=True)
    exact = find_exact_duplicates(df)
    log["dropped_exact_duplicates"] = int(exact.sum())
    log["same_text_kept_outside_window"] = int(df.duplicated(["ticker", "title_norm"]).sum() - exact.sum())
    df = df[~exact].reset_index(drop=True)

    # b) near-duplicates with blocking
    if near_dups:
        t0 = time.time()
        dup_of = find_near_duplicates(df)
        is_dup = dup_of >= 0
        log["dropped_near_duplicates"] = int(is_dup.sum())
        log["near_dup_seconds"] = round(time.time() - t0, 1)
        pairs = pd.DataFrame({
            "ticker": df.loc[is_dup, "ticker"].values,
            "kept_time": df.loc[dup_of[is_dup], "datetime_utc"].values,
            "kept_title": df.loc[dup_of[is_dup], "title"].values,
            "dropped_time": df.loc[is_dup, "datetime_utc"].values,
            "dropped_title": df.loc[is_dup, "title"].values,
        })
        pairs.sample(min(50, len(pairs)), random_state=config.SEED).to_csv(
            config.OUTPUT_DIR / "05_near_dup_examples.csv", index=False)
        df = df[~is_dup].reset_index(drop=True)

    # market-time fields
    # A time of day is known only if the raw value has one ("2015-03-04" has
    # none). Converting a date-only value from UTC to New York would move it to
    # 19:00 or 20:00 the day before, so those rows keep their calendar date.
    # "2013-07-09 00:00:00 UTC" carries no real time either: exactly midnight
    # is how FNSPID stores a date without a time.
    raw_time = df["date_raw"].str.extract(r"(\d{1,2}:\d{2}(?::\d{2})?)", expand=False)
    real_time = raw_time.notna() & ~raw_time.isin(["00:00", "00:00:00"])
    log["share_raw_with_real_time"] = round(float(real_time.mean()), 4)
    df["has_time"] = real_time.astype(bool) & config.USE_TIME_OF_DAY
    ny = df["datetime_utc"].dt.tz_convert(config.MARKET_TZ)
    df["datetime_ny"] = ny.where(df["has_time"])
    df["date_ny"] = ny.dt.tz_localize(None).dt.normalize().where(
        df["has_time"], df["datetime_utc"].dt.tz_localize(None).dt.normalize())
    df["after_close"] = (ny.dt.hour >= config.MARKET_CLOSE_HOUR) | ~df["has_time"]
    df["year"] = df["date_ny"].dt.year

    # The period in config is in New York dates. A few headlines just after
    # midnight UTC on 1 January 2009 fall on 31 December 2008 in New York.
    in_period = df["date_ny"].between(pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE))
    log["dropped_outside_period_ny"] = int((~in_period).sum())
    df = df[in_period].reset_index(drop=True)

    df.insert(0, "news_id", np.arange(len(df)))   # stable id used by all later steps
    df.to_parquet(config.PROCESSED_DIR / "news_clean.parquet", index=False)

    log.update({
        "rows_final": len(df),
        "company_names_filled_in": sorted(config.COMPANY_NAMES),
        "share_mentions_firm": round(float(df["mentions_firm"].mean()), 4),
        "share_mentions_firm_per_ticker": df.groupby("ticker")["mentions_firm"].mean().round(3).to_dict(),
        "share_with_time_of_day": round(float(df["has_time"].mean()), 4),
        "share_after_close_or_no_time": round(float(df["after_close"].mean()), 4),
        "rows_per_year": df["year"].value_counts().sort_index().to_dict(),
        "rows_per_ticker": df["ticker"].value_counts().to_dict(),
    })
    print(json.dumps(log, indent=2, default=str))
    write_log(config.OUTPUT_DIR / "05_clean_dedup_log.json", log)


if __name__ == "__main__":
    main(near_dups="--no-near-dups" not in sys.argv)
