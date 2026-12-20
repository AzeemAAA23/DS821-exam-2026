"""
Step 10c: Is the next-session link an in-sample effect?

Added 18 Dec 2026, after step 10. Step 10 reports 2009-2020 and 2017-2020, which
overlap. Here the two periods are kept apart and the in-sample effect is tested
directly. The reading of each test is written down below, before the run.

Course link: L4 s. 40 (IC within each quarter, averaged over quarters),
L5 (an efficient market leaves little to predict).

Input:  data/processed/headline_scores.parquet   (step 10)
        data/processed/llm_labels.parquet, llm_labels_extra.parquet (steps 07, 08b)
        data/processed/news_clean.parquet          (to rebuild the training split of step 08)
        data/interim/prices.parquet, prices_market.parquet
Output: outputs/10c_periods.csv, 10c_seen_vs_unseen.csv, 10c_teacher_vs_student.csv,
        outputs/10c_economic_size.csv, 10c_period_split_log.json

1. Periods apart
   IC for 2009-2016 (the students' training period) and for 2017-2020, for every
   signal and day, and the difference between the periods with a Welch t-test over
   quarters. Reading: if the next-session IC is only present before 2017 and the
   difference is clear, the full-period result is an early-period effect.

2. Seen and unseen headlines, 2009-2016
   Only firm-days with a single headline, so that busy news days (which are more
   likely to contain a training headline) do not drive the comparison.
     seen:   the headline is one of the 4,500 the main students trained on
     unseen: the teacher never labelled it for the main students
   The teacher's pool was a random draw, so the groups differ only in whether the
   students learned from the headline. Reading: a clearly higher next-session IC on
   seen headlines means the in-sample effect comes from training, for example
   because the teacher's labels carry knowledge of what happened next (look-ahead);
   no difference means it does not.

3. Teacher and student on the same headlines, 2009-2016
   The 5,000 extra teacher labels (step 08b) were never used by the main DistilBERT.
   On single-headline firm-days whose headline has such a label, the teacher's
   S = p(positive) - p(negative) and the student's S are compared on the same
   events, paired by quarter. This is the only place where the teacher itself
   meets returns. Reading: if the teacher's next-session IC is not clearly above the
   student's, the student loses nothing as a signal; if it is, the teacher is either
   the better signal or knows the outcome, which this test cannot separate.

4. Economic size, measured like the IC
   Step 10b reports the long-short spread (buy firm-days with S above 1/3 and sell
   those below -1/3 at the next open) with a standard error that treats firm-days
   as independent, which is too small: firms move together on a day. Here the
   spread is computed once per quarter and averaged over quarters, with
   t = mean / sd * sqrt(number of quarters), as for the IC (L4). A quarter needs at
   least 10 firm-days in each group (fixed before the run). The spread pooled over
   all firm-days is printed too; it should match 10b.

Quarters with fewer than 30 firm-days in a group are skipped, as in step 10. Rule
fixed before the run: if fewer than 16 of the 32 quarters of 2009-2016 reach 30
seen firm-days, rerun with --min-events 20 and report both.

Run:  python src/10c_period_split.py            (CPU, a few minutes)
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from text_utils import write_log  # noqa: E402

_spec = importlib.util.spec_from_file_location("step10", Path(__file__).with_name("10_returns.py"))
step10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step10)
step08 = step10.step08

SIGNALS = step10.SIGNALS
OOS_START = pd.Timestamp(step10.OOS_START)
DAYS = [-1, 0, 1, "1oc", 2]


def ic_by_quarter(ev, signal, day):
    by_q = step10.information_coefficients(ev, signal, day)
    return by_q.set_index("quarter")["ic_direction"].dropna() if len(by_q) else pd.Series(dtype=float)


def mean_t(x):
    x = x.dropna()
    if len(x) < 2:
        return np.nan, np.nan, len(x)
    return x.mean(), x.mean() / x.std(ddof=1) * np.sqrt(len(x)), len(x)


def welch(a, b):
    """Difference of mean quarterly IC (a - b), with a Welch t and its degrees of freedom."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return a.mean() - b.mean(), (a.mean() - b.mean()) / np.sqrt(va + vb), df


def paired(a, b):
    """Mean of (a - b) over quarters where both exist, with t."""
    d = (a - b).dropna()
    m, t, n = mean_t(d)
    return m, t, n


def r(x, k=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def main():
    parser = argparse.ArgumentParser(description="Step 10c: periods apart, seen vs unseen, teacher vs student")
    parser.add_argument("--min-events", type=int, default=step10.MIN_EVENTS_PER_QUARTER,
                        help="minimum firm-days per quarter and group (default as in step 10)")
    args = parser.parse_args()
    step10.MIN_EVENTS_PER_QUARTER = args.min_events

    news = pd.read_parquet(config.PROCESSED_DIR / "headline_scores.parquet")

    # Which headlines the main students learned from (the same split as step 08)
    train, val = step08.split_by_title(step08.load_data())
    main_labelled = set(pd.read_parquet(config.PROCESSED_DIR / "llm_labels.parquet")["news_id"])
    extra = pd.read_parquet(config.PROCESSED_DIR / "llm_labels_extra.parquet")
    extra = extra[~extra["news_id"].isin(main_labelled)]
    news["seen"] = news["news_id"].isin(set(train["news_id"])).astype(float)
    news["unseen"] = (~news["news_id"].isin(main_labelled)).astype(float)
    news["teacher"] = news["news_id"].map(extra.set_index("news_id").eval("p_positive - p_negative"))
    news["has_teacher"] = news["teacher"].notna().astype(float)

    ar, ar_oc, calendar, market, _ = step10.abnormal_returns()
    cols = SIGNALS + ["seen", "unseen", "teacher", "has_teacher"]
    ev = step10.make_events(news, ar, ar_oc, calendar, signals=cols)
    ins, oos = ev[ev["date"] < OOS_START], ev[ev["date"] >= OOS_START]
    print(f"{len(ev):,} firm-days: {len(ins):,} in 2009-2016, {len(oos):,} after; benchmark {market}")

    # 1. Periods apart
    rows = []
    for s in SIGNALS:
        for day in DAYS:
            a, b = ic_by_quarter(ins, s, day), ic_by_quarter(oos, s, day)
            (ma, ta, na), (mb, tb, nb) = mean_t(a), mean_t(b)
            d, td, dfd = welch(b, a)
            rows.append({"signal": s, "day": str(day), "ic_2009_2016": r(ma), "t_2009_2016": r(ta, 2),
                         "quarters_2009_2016": na, "ic_2017_2020": r(mb), "t_2017_2020": r(tb, 2),
                         "quarters_2017_2020": nb, "difference": r(d), "t_difference": r(td, 2),
                         "df_welch": r(dfd, 1)})
    periods = pd.DataFrame(rows)
    periods.to_csv(config.OUTPUT_DIR / "10c_periods.csv", index=False)

    # 2. Seen and unseen, single-headline firm-days in 2009-2016
    single = ins[ins["n_headlines"] == 1]
    seen, unseen = single[single["seen"] == 1], single[single["unseen"] == 1]
    rows = []
    for day in DAYS:
        a, b = ic_by_quarter(seen, "distilbert", day), ic_by_quarter(unseen, "distilbert", day)
        (ma, ta, na), (mb, tb, nb) = mean_t(a), mean_t(b)
        d, td, nd = paired(a, b)
        rows.append({"day": str(day), "ic_seen": r(ma), "t_seen": r(ta, 2), "quarters_seen": na,
                     "ic_unseen": r(mb), "t_unseen": r(tb, 2), "quarters_unseen": nb,
                     "seen_minus_unseen": r(d), "t_paired": r(td, 2), "quarters_paired": nd})
    seen_tab = pd.DataFrame(rows)
    seen_tab.to_csv(config.OUTPUT_DIR / "10c_seen_vs_unseen.csv", index=False)

    # 3. Teacher and student on the same single-headline firm-days in 2009-2016
    both = single[single["has_teacher"] == 1]
    rows = []
    for day in DAYS:
        a, b = ic_by_quarter(both, "teacher", day), ic_by_quarter(both, "distilbert", day)
        (ma, ta, na), (mb, tb, nb) = mean_t(a), mean_t(b)
        d, td, nd = paired(a, b)
        rows.append({"day": str(day), "ic_teacher": r(ma), "t_teacher": r(ta, 2), "ic_student": r(mb),
                     "t_student": r(tb, 2), "teacher_minus_student": r(d), "t_paired": r(td, 2),
                     "quarters": nd})
    ts_tab = pd.DataFrame(rows)
    ts_tab.to_csv(config.OUTPUT_DIR / "10c_teacher_vs_student.csv", index=False)

    # 4. Economic size, one long-short spread per quarter (basis points, before costs)
    grp = np.select([ev["distilbert"] > 1 / 3, ev["distilbert"] < -1 / 3], ["positive", "negative"], "neutral")
    x = pd.DataFrame({"quarter": ev["quarter"], "date": ev["date"], "group": grp,
                      "ar": ev["ar_1oc"] * 1e4}).dropna(subset=["ar"])
    rows = []
    for period, d in (("2009-2016", x[x["date"] < OOS_START]), ("2017-2020", x[x["date"] >= OOS_START]),
                      ("2009-2020", x)):
        m = d[d["group"] != "neutral"].groupby(["quarter", "group"])["ar"].agg(["mean", "size"]).unstack()
        if m.empty or "positive" not in m["mean"] or "negative" not in m["mean"]:
            continue
        ok = (m["size"]["positive"] >= 10) & (m["size"]["negative"] >= 10)
        spread = (m["mean"]["positive"] - m["mean"]["negative"])[ok]
        mq, tq, nq = mean_t(spread)
        pooled = d.loc[d["group"] == "positive", "ar"].mean() - d.loc[d["group"] == "negative", "ar"].mean()
        rows.append({"period": period, "long_short_bp": r(mq, 2), "t": r(tq, 2), "quarters": nq,
                     "se_bp": r(spread.std(ddof=1) / np.sqrt(nq), 2) if nq > 1 else None,
                     "pooled_long_short_bp": r(pooled, 2),
                     "firm_days_positive": int((d["group"] == "positive").sum()),
                     "firm_days_negative": int((d["group"] == "negative").sum())})
    econ = pd.DataFrame(rows)
    econ.to_csv(config.OUTPUT_DIR / "10c_economic_size.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n1. IC by period (DistilBERT and the other signals), difference = 2017-2020 minus 2009-2016")
    print(periods.to_string(index=False))
    print(f"\n2. Seen vs unseen headlines, single-headline firm-days 2009-2016 "
          f"({len(seen):,} seen, {len(unseen):,} unseen)")
    print(seen_tab.to_string(index=False))
    print(f"\n3. Teacher vs student on the same {len(both):,} single-headline firm-days 2009-2016")
    print(ts_tab.to_string(index=False))

    print("\n4. Economic size: long-short at the next open, DistilBERT, one spread per quarter (bp, before costs)")
    print(econ.to_string(index=False))

    write_log(config.OUTPUT_DIR / "10c_period_split_log.json",
              {"min_events_per_quarter": args.min_events, "firm_days": len(ev),
               "firm_days_2009_2016": len(ins), "firm_days_2017_2020": len(oos),
               "single_headline_firm_days_2009_2016": len(single), "seen": len(seen), "unseen": len(unseen),
               "teacher_and_student": len(both), "periods": periods.to_dict("records"),
               "seen_vs_unseen": seen_tab.to_dict("records"),
               "teacher_vs_student": ts_tab.to_dict("records"),
               "economic_size": econ.to_dict("records")})


if __name__ == "__main__":
    main()
