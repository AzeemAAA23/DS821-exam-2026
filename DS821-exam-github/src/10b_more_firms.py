"""
Step 10b: The return test on firms the students have never seen.

Course link: L4 s. 40 (IC within quarters), coding challenge 5 (AR against SPY),
coding challenge 6 and L6 s. 22 (report which firms were not linked and why).

Why
  Steps 01-10 use 25 firms. The labels, the teacher and the students stay as
  they are. Here the trained students score the headlines of the next
  N_EXTRA_FIRMS firms by number of headlines, firms they never saw, and the
  return test is repeated on them and on all firms together.
  This is what distillation buys: the teacher would need many GPU hours for
  these headlines (see the log), the students need minutes. With more firms the
  information coefficient is measured more precisely (noise about 1/sqrt(N)).

Input:  data/interim/news_slim.parquet, the price archive, outputs/04_ticker_counts.csv
        data/processed/news_clean.parquet and headline_scores.parquet (the 25 firms)
        data/models/ (students), FinBERT
Output: outputs/10b_extra_firms.csv     (every candidate: chosen or why not)
        outputs/10b_ic.csv              (IC for each firm group, period, signal, day)
        outputs/10b_economic_size.csv   (next-session AR in basis points by sentiment group)
        data/interim/prices_extra.parquet
        data/processed/headline_scores_extra.parquet
        outputs/10b_more_firms_log.json

Choosing the extra firms (same rules as step 04, plus a fund filter)
  Walk down the ticker list by number of headlines, skip the 25 firms, funds in
  EXCLUDE_TICKERS, tickers without a price file or with news in too few years,
  and tickers whose prices cover less than MIN_PRICE_COVERAGE of their news.
  Funds: a ticker is skipped if more than FUND_SHARE of its headlines mention
  ETF, fund, index or trust. The keyword filter misses funds whose headlines are
  general market news, so the list was then read by hand: funds and tickers that
  changed company during 2009-2020 are removed (HAND_EXCLUDE) and not replaced.

Cleaning (same as step 05)
  Short titles, exact and near-duplicate headlines are dropped. There are no
  company names for these firms, so the "names its firm" filter of step 05
  cannot be used. To compare like with like, the 25 firms are also tested with
  all their headlines, not only those that name the firm.

Firm groups in the output
  25 firms, names firm   the main result of step 10
  25 firms, all          the same firms, every headline
  extra firms, all       the new firms (never seen in training)
  all firms, all         both together
"""
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import normalize_title, student_text, write_log  # noqa: E402


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step04 = load_step("04_choose_tickers.py", "step04")
step05 = load_step("05_clean_dedup.py", "step05")
step10 = load_step("10_returns.py", "step10")

N_EXTRA_FIRMS = 75
FUND_SHARE = 0.2
# Removed by hand after reading the list of the 75 chosen (L6 s. 22: check by eye).
# They are not replaced, so no unchecked ticker enters the test.
HAND_EXCLUDE = {
    "GXC": "fund: SPDR S&P China ETF",
    "PGJ": "fund: Invesco Golden Dragon China ETF",
    "FXP": "fund: ProShares UltraShort FTSE China 50",
    "XPP": "fund: ProShares Ultra FTSE China 50",
    "EWI": "fund: iShares MSCI Italy ETF",
    "EWU": "fund: iShares MSCI United Kingdom ETF",
    "VNQ": "fund: Vanguard Real Estate ETF",
    "RSP": "fund: Invesco S&P 500 Equal Weight ETF",
    "CHN": "fund: China Fund (closed-end fund)",
    "GOLD": "ticker reused: Randgold Resources until 2019, Barrick Gold after",
    "DD": "ticker reused: E.I. du Pont until 2017, DuPont de Nemours from 2019",
    "AA": "ticker reused: Alcoa Inc. until the 2016 split, Alcoa Corp. after",
}
FUND_WORDS = re.compile(r"\b(?:etf|etfs|fund|funds|index|trust)\b")


def choose_firms(chosen):
    counts = pd.read_csv(config.OUTPUT_DIR / "04_ticker_counts.csv", index_col=0)
    members = step04.price_members(config.PRICE_ZIP)
    cand = [t for t in counts.index if t not in chosen][: N_EXTRA_FIRMS * 4]
    news = pd.read_parquet(config.INTERIM_DIR / "news_slim.parquet", filters=[("ticker", "in", cand)])
    news["date"] = news["datetime_utc"].dt.tz_localize(None).dt.normalize()
    fund_share = news.groupby("ticker")["title"].apply(
        lambda t: t.str.lower().str.contains(FUND_WORDS).mean())

    picked, prices, rows = [], [], []
    for t in cand:
        if len(picked) == N_EXTRA_FIRMS:
            break
        reason = None
        if t in config.EXCLUDE_TICKERS:
            reason = "fund (EXCLUDE_TICKERS)"
        elif fund_share.get(t, 0) > FUND_SHARE:
            reason = f"probably a fund: {fund_share[t]:.0%} of headlines say ETF/fund/index/trust"
        elif t not in members:
            reason = "no price file"
        elif not counts.loc[t, "covers_years"]:
            reason = "news in too few years"
        else:
            px = step04.read_prices(config.PRICE_ZIP, members[t], t)
            d = news.loc[news["ticker"] == t, "date"]
            cov = float(d.between(px["date"].min(), px["date"].max()).mean())
            if cov < config.MIN_PRICE_COVERAGE:
                reason = f"prices cover only {cov:.0%} of its news"
            else:
                picked.append(t)
                prices.append(px)
        rows.append({"ticker": t, "n_headlines": int(counts.loc[t, "n_headlines"]),
                     "fund_word_share": round(float(fund_share.get(t, 0)), 3),
                     "chosen": reason is None, "reason": reason or ""})
    table = pd.DataFrame(rows)
    hand = table["ticker"].isin(list(HAND_EXCLUDE)) & table["chosen"]
    table.loc[hand, "reason"] = table.loc[hand, "ticker"].map(HAND_EXCLUDE) + " (removed by hand)"
    table.loc[hand, "chosen"] = False
    table.to_csv(config.OUTPUT_DIR / "10b_extra_firms.csv", index=False)
    keep = [t for t in picked if t not in HAND_EXCLUDE]
    prices = [p for t, p in zip(picked, prices) if t not in HAND_EXCLUDE]
    print(f"Removed by hand: {int(hand.sum())} of {len(picked)} ({', '.join(table.loc[hand, 'ticker'])})")
    return keep, pd.concat(prices, ignore_index=True), news[news["ticker"].isin(keep)]


def clean(df):
    """Step 05 without the firm-name filter."""
    df = df.copy()
    df["title_norm"] = df["title"].map(normalize_title)
    df = df[df["title_norm"].str.split().str.len() >= config.MIN_TITLE_WORDS]
    df = df.sort_values(["ticker", "datetime_utc"]).reset_index(drop=True)
    df = df[~step05.find_exact_duplicates(df)].reset_index(drop=True)
    df = df[step05.find_near_duplicates(df) < 0].reset_index(drop=True)
    df["date_ny"] = df["datetime_utc"].dt.tz_localize(None).dt.normalize()   # as step 05 (no time of day)
    df = df[df["date_ny"].between(pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE))]
    df = df.reset_index(drop=True)
    df.insert(0, "news_id", np.arange(len(df)) + 10_000_000)                 # never equal to a step-05 id
    return df


def economic_size(ev, name):
    """How large is the next-session effect in basis points? DistilBERT groups as in
    step 10 (S above 1/3 positive, below -1/3 negative). The long-short spread is
    what buying positive and selling negative firm-days at the next open would
    have earned on average, before trading costs. Standard errors treat firm-days
    as independent, so they are too small (firms move together on a day)."""
    rows = []
    g = np.select([ev["distilbert"] > 1 / 3, ev["distilbert"] < -1 / 3], ["positive", "negative"], "neutral")
    for period, start in (("2009-2020", None), (f"{step10.OOS_START[:4]}-{config.END_DATE[:4]}", step10.OOS_START)):
        keep = np.ones(len(ev), bool) if start is None else (ev["date"] >= start).to_numpy()
        x = pd.DataFrame({"group": g[keep], "ar": ev.loc[keep, "ar_1oc"].to_numpy() * 1e4}).dropna()
        m = x.groupby("group")["ar"].agg(["mean", "std", "size"])
        if not {"positive", "negative"} <= set(m.index):
            continue
        spread = m.loc["positive", "mean"] - m.loc["negative", "mean"]
        se = np.sqrt(sum(m.loc[k, "std"] ** 2 / m.loc[k, "size"] for k in ("positive", "negative")))
        rows.append({"group": name, "period": period,
                     **{f"{k}_bp": round(m.loc[k, "mean"], 2) for k in m.index},
                     **{f"n_{k}": int(m.loc[k, "size"]) for k in m.index},
                     "long_short_bp": round(spread, 2), "long_short_se_bp": round(se, 2)})
    return rows


def main():
    t_start = time.time()
    chosen = json.loads((config.INTERIM_DIR / "tickers.json").read_text())
    extra, prices_extra, news_extra = choose_firms(chosen)
    prices_extra.to_parquet(config.INTERIM_DIR / "prices_extra.parquet", index=False)
    print(f"Extra firms ({len(extra)}): {extra}")
    print("Check outputs/10b_extra_firms.csv by eye: any fund left? Add it to config.EXCLUDE_TICKERS.")

    news_extra = clean(news_extra)[["news_id", "ticker", "title", "date_ny"]]
    # Reuse scores from an earlier run for headlines already scored (same ticker,
    # date and title), so a changed list of firms only scores the new ones.
    scored_extra = config.PROCESSED_DIR / "headline_scores_extra.parquet"
    key = ["ticker", "date_ny", "title"]
    signals = step10.SIGNALS
    if scored_extra.exists():
        old_scores = pd.read_parquet(scored_extra)[key + signals].drop_duplicates(key)
        news_extra = news_extra.merge(old_scores, on=key, how="left")
    else:
        news_extra = news_extra.assign(**{s: np.nan for s in signals})
    todo = news_extra[signals[0]].isna().to_numpy()
    seconds_scoring = None
    if todo.any():
        print(f"Scoring {int(todo.sum()):,} headlines of the extra firms "
              f"({int((~todo).sum()):,} reused from an earlier run) ...")
        t0 = time.time()
        scores = step10.score_headlines([student_text(t) for t in news_extra.loc[todo, "title"]])
        seconds_scoring = time.time() - t0
        news_extra.loc[todo, signals] = scores[signals].to_numpy()
    news_extra.to_parquet(scored_extra, index=False)

    # The 25 firms: the scored firm-named headlines from step 10, plus the others
    main_scored = pd.read_parquet(config.PROCESSED_DIR / "headline_scores.parquet")
    all25 = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet",
                            columns=["news_id", "ticker", "title", "date_ny", "mentions_firm"])
    others = all25[~all25["news_id"].isin(main_scored["news_id"])].reset_index(drop=True)
    scored_others = config.PROCESSED_DIR / "headline_scores_25_other.parquet"
    if scored_others.exists() and len(pd.read_parquet(scored_others, columns=["news_id"])) == len(others):
        others = pd.read_parquet(scored_others)
    elif len(others):
        print(f"Scoring {len(others):,} headlines of the 25 firms that do not name the firm ...")
        others = pd.concat([others, step10.score_headlines([student_text(t) for t in others["title"]])], axis=1)
        others.to_parquet(scored_others, index=False)
    all25_scored = pd.concat([main_scored, others], ignore_index=True) if len(others) else main_scored

    px = pd.concat([pd.read_parquet(config.INTERIM_DIR / "prices.parquet"), prices_extra], ignore_index=True)
    ar, ar_oc, calendar, market, bad = step10.abnormal_returns(px=px)
    groups = {
        "25 firms, names firm": main_scored,
        "25 firms, all": all25_scored,
        f"{len(extra)} extra firms, all": news_extra,
        f"all {25 + len(extra)} firms, all": pd.concat([all25_scored, news_extra], ignore_index=True),
    }
    tables, econ = [], []
    for name, news in groups.items():
        ev = step10.make_events(news, ar, ar_oc, calendar)
        ic, _ = step10.ic_table(ev)
        tables.append(ic.assign(group=name, firms=ev["ticker"].nunique(), firm_days=len(ev)))
        econ += economic_size(ev, name)
    ic = pd.concat(tables, ignore_index=True)
    ic.to_csv(config.OUTPUT_DIR / "10b_ic.csv", index=False)
    econ = pd.DataFrame(econ)
    econ.to_csv(config.OUTPUT_DIR / "10b_economic_size.csv", index=False)

    # What the teacher would have needed for the same headlines
    teacher_s = json.loads((config.OUTPUT_DIR / "07_llm_pool_log.json").read_text())["seconds_per_1000"]
    n_new = len(news_extra) + len(others)
    breadth = {"headlines_scored_here": n_new,
               "teacher_gpu_hours_for_them": round(n_new * teacher_s / 1000 / 3600, 1),
               "students_and_finbert_minutes": None if seconds_scoring is None else round(seconds_scoring / 60, 1),
               "note": "minutes cover only the headlines scored in this run"}

    for day in (1, "1oc", 2):
        t = ic[(ic["signal"] == "distilbert") & (ic["day"].astype(str) == str(day))]
        show = t.pivot_table(index="group", columns="period", values="ic_direction")
        show_t = t.pivot_table(index="group", columns="period", values="ic_direction_t")
        print(f"\nDistilBERT, IC direction for day {day} (t):")
        print(show.round(3).astype(str).add(" (t ").add(show_t.round(1).astype(str)).add(")").to_string())
    t = ic[(ic["day"].astype(str) == "1oc") & (ic["period"] != "2009-2020")]
    show = t.pivot_table(index="group", columns="signal", values="ic_direction")
    show_t = t.pivot_table(index="group", columns="signal", values="ic_direction_t")
    print("\nAll signals, day 1oc, 2017-2020 (t):")
    print(show.round(3).astype(str).add(" (t ").add(show_t.round(1).astype(str)).add(")").to_string())
    print("\nEconomic size at the next open (DistilBERT groups, mean intraday AR in basis points, before costs):")
    print(econ.to_string(index=False))
    print(f"\nBreadth: {breadth}")

    write_log(config.OUTPUT_DIR / "10b_more_firms_log.json",
              {"extra_firms": extra, "n_extra_firms": len(extra), "n_headlines_extra": len(news_extra),
               "n_headlines_25_not_naming_firm": len(others), "prices_set_missing": bad,
               "fund_share_threshold": FUND_SHARE, "breadth": breadth,
               "minutes_total": round((time.time() - t_start) / 60, 1)})


if __name__ == "__main__":
    main()
