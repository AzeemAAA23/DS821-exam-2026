"""
Step 10: Does headline sentiment tell us something about returns?

Course link: L4 s. 40 (returns not prices, abnormal returns against the market,
start the clock when the article is public, two targets AR and |AR|, IC within
each quarter averaged over quarters), coding challenge 5 (log returns minus
SPY), L5 s. 9-12 (Granger: does yesterday's sentiment predict today's return,
and do yesterday's returns predict today's sentiment?).

Input:  data/processed/news_clean.parquet   (all headlines of the 25 firms)
        data/interim/prices.parquet, prices_market.parquet (SPY)
        data/models/                         (students, step 08), FinBERT
Output: data/processed/headline_scores.parquet  (sentiment of every headline)
        outputs/10_ic.csv, 10_ic_by_quarter.csv  (information coefficients)
        outputs/10_event_study.csv and .png      (mean AR around the news)
        outputs/10_granger.csv                   (both directions, lags 1, 3, 5)
        outputs/10_returns_log.json

Why the students
  The teacher labelled 5,300 headlines in about 1.5 hours. Scoring all 42,844
  headlines that name their firm would take it about 13 GPU hours. The students
  do it in about a minute: that is the point of distillation. FinBERT is scored
  as the off-the-shelf comparison.

Sentiment score
  S = p(positive) - p(negative), between -1 and 1. Several headlines for the same
  firm on the same trading day are averaged.

Timing (the dates are calendar dates without a time of day, see step 05)
  Day 0 is the first trading day on or after the headline's date. Relative to it:
    day -1  the return before the news: should show nothing, unless the headline
            reports a move that already happened (e.g. "shares rise")
    day 0   mixed: contains the reaction to news published before the close,
            but also returns before news published after the close
    day +1  the next trading day: contains the reaction to news published
            after the close of day 0, so it is not yet a tradable return
    day 1oc day +1 from its open to its close: the first return an investor
            could certainly trade on, because every headline was public before
            the next open (whether its date is in UTC or New York time)
    day +2  the day after: a check in case some dates are wrong
  Returns are log returns of the adjusted close, minus SPY (coding challenge 5).
  Day 1oc uses the unadjusted open and close of the same day for the firm and
  for SPY, so both prices are on the same basis.

Information coefficient (L4 s. 40)
  Within each quarter, the Spearman rank correlation between S and the AR of a
  given day (direction) and between |S| and |AR| (size). The mean over quarters
  and t = mean / sd * sqrt(number of quarters). Reported for all years and for
  2017-2020, which the students never saw in training.

Granger (L5 s. 10)
  Panel of firm-days (no news = S of 0). Two regressions with p = 1, 3, 5 lags:
    AR_t = a + sum b_j AR_t-j + sum c_j S_t-j     (does sentiment lead returns?)
    S_t  = a + sum b_j S_t-j  + sum c_j AR_t-j    (do returns lead sentiment?)
  H0: all c_j = 0, F-test with standard errors clustered by day (all firms share
  the day's market news). As the lecture stresses, this is prediction in time,
  not causation, and an efficient market leaves little to predict.

Robustness (--exclude-price-moves)
  Headlines that report a price move (PRICE_MOVE_PATTERN in config) describe
  returns rather than predict them, and the label rules count an explicit rise
  as positive. The run without them reuses the scores and writes every output
  with the suffix _no_price_moves.
"""
import argparse
import json
import sys
from pathlib import Path

import importlib.util
import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

_spec = importlib.util.spec_from_file_location("step08", Path(__file__).with_name("08_train_students.py"))
step08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step08)
device = step08.device

LABELS = config.LABELS
POS, NEG = LABELS.index("positive"), LABELS.index("negative")
SIGNALS = ["tfidf_lr", "emb_lr", "distilbert", "finbert"]
NAMES = {"tfidf_lr": "TF-IDF + LR", "emb_lr": "Embeddings + LR", "distilbert": "DistilBERT",
         "finbert": "FinBERT (off the shelf)"}
DAYS = [-1, 0, 1, 2]
MIN_EVENTS_PER_QUARTER = 30
OOS_START = f"{int(config.TRAIN_END[:4]) + 1}-01-01"


# ---- Sentiment scores ------------------------------------------------------

def score_headlines(texts):
    """S = p(positive) - p(negative) for every signal."""
    out = {}
    tfidf = joblib.load(config.MODELS_DIR / "tfidf_lr.joblib")
    p = tfidf.predict_proba(texts)                    # columns follow classes_ (0, 1, 2 = LABELS)
    out["tfidf_lr"] = p[:, POS] - p[:, NEG]

    emb = joblib.load(config.MODELS_DIR / "emb_lr.joblib")
    p = emb["classifier"].predict_proba(step08.Embedder(emb["embed_model"])(texts))
    out["emb_lr"] = p[:, POS] - p[:, NEG]

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    bert_dir = config.MODELS_DIR / "distilbert"
    tok = AutoTokenizer.from_pretrained(bert_dir)
    bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch = tok(texts[i:i + 64], padding=True, truncation=True, max_length=config.BERT_MAX_LEN,
                        return_tensors="pt").to(device)
            probs.append(torch.softmax(bert(**batch).logits, dim=1).cpu())
    p = torch.cat(probs).numpy()
    out["distilbert"] = p[:, POS] - p[:, NEG]

    finbert = pipeline("text-classification", model=config.FINBERT_MODEL, top_k=None,
                       device=0 if device == "cuda" else -1)          # coding challenge 1
    res = finbert(texts, batch_size=32, truncation=True)
    d = [{r["label"].lower(): r["score"] for r in row} for row in res]
    out["finbert"] = np.array([x.get("positive", 0) - x.get("negative", 0) for x in d])
    return pd.DataFrame(out)


# ---- Returns ---------------------------------------------------------------

def abnormal_returns(px=None, mk=None):
    """Wide table: trading days x tickers, log return minus SPY (coding challenge 5)."""
    px = pd.read_parquet(config.INTERIM_DIR / "prices.parquet") if px is None else px.copy()
    mk = pd.read_parquet(config.INTERIM_DIR / "prices_market.parquet") if mk is None else mk.copy()
    col = "adj_close" if "adj_close" in px.columns else "close"
    # Some rows in the price files have a price of 0 (mostly the open in early
    # years). log(0) is -inf and would enter the rank correlations as an extreme
    # value, so prices <= 0 are treated as missing.
    bad = {}
    for name, d in (("firms", px), ("market", mk)):
        for c in {col, "close", "open"}:
            mask = d[c] <= 0
            bad[f"{name}_{c}_nonpositive"] = int(mask.sum())
            d.loc[mask, c] = np.nan
    print(f"Prices <= 0 set to missing: {bad}")
    calendar = pd.DatetimeIndex(sorted(mk["date"].unique()))
    logp = px.pivot_table(index="date", columns="ticker", values=col).reindex(calendar).pipe(np.log)
    ret = logp.diff()
    ret_m = np.log(mk.set_index("date")[col].reindex(calendar)).diff()
    # Intraday (open to close of the same day): buy at the open, after an overnight
    # headline is public. Open and close of one day need no split adjustment.
    oc = (np.log(px.pivot_table(index="date", columns="ticker", values="close"))
          - np.log(px.pivot_table(index="date", columns="ticker", values="open"))).reindex(calendar)
    mk_i = mk.set_index("date").reindex(calendar)
    oc_m = np.log(mk_i["close"]) - np.log(mk_i["open"])
    ar, ar_oc = ret.sub(ret_m, axis=0), oc.sub(oc_m, axis=0)
    ar, ar_oc = ar.replace([np.inf, -np.inf], np.nan), ar_oc.replace([np.inf, -np.inf], np.nan)
    return ar, ar_oc, calendar, str(mk["ticker"].iloc[0]), bad


# ---- Analyses --------------------------------------------------------------

def information_coefficients(ev, signal, day, quarters_from=None):
    import warnings
    from scipy.stats import ConstantInputWarning, spearmanr
    warnings.filterwarnings("ignore", category=ConstantInputWarning)
    rows = []
    d = ev if quarters_from is None else ev[ev["date"] >= quarters_from]
    for q, g in d.groupby("quarter"):
        g = g.dropna(subset=[f"ar_{day}"])
        if len(g) < MIN_EVENTS_PER_QUARTER:
            continue
        direction = spearmanr(g[signal], g[f"ar_{day}"]).statistic
        size = spearmanr(g[signal].abs(), g[f"ar_{day}"].abs()).statistic
        rows.append({"quarter": str(q), "n": len(g), "ic_direction": direction, "ic_size": size})
    return pd.DataFrame(rows)


def summarise_ic(by_q):
    if by_q.empty:                      # no quarter with enough events
        return {"ic_direction": np.nan, "ic_direction_t": np.nan, "ic_size": np.nan, "ic_size_t": np.nan,
                "quarters": 0, "events": 0}
    out = {}
    for k in ("ic_direction", "ic_size"):
        x = by_q[k].dropna()
        out[k] = round(x.mean(), 4)
        out[f"{k}_t"] = round(x.mean() / x.std(ddof=1) * np.sqrt(len(x)), 2) if len(x) > 1 else np.nan
    out["quarters"] = len(by_q)
    out["events"] = int(by_q["n"].sum())
    return out


def granger(panel, signal, lags):
    import statsmodels.api as sm
    rows = []
    for y, x, direction in ((("ar", signal, "sentiment -> returns")), (signal, "ar", "returns -> sentiment")):
        X = pd.DataFrame({f"{y}_l{j}": panel.groupby("ticker")[y].shift(j) for j in range(1, lags + 1)})
        for j in range(1, lags + 1):
            X[f"{x}_l{j}"] = panel.groupby("ticker")[x].shift(j)
        d = pd.concat([panel[[y, "date"]], X], axis=1).dropna()
        fit = sm.OLS(d[y], sm.add_constant(d[X.columns])).fit(
            cov_type="cluster", cov_kwds={"groups": d["date"].factorize()[0]})
        test = fit.f_test(", ".join(f"{x}_l{j} = 0" for j in range(1, lags + 1)))
        rows.append({"signal": signal, "direction": direction, "lags": lags, "n": int(fit.nobs),
                     "F": round(float(np.squeeze(test.fvalue)), 3), "p_value": round(float(test.pvalue), 4),
                     "sum_of_coefficients": round(float(fit.params[[f"{x}_l{j}" for j in range(1, lags + 1)]].sum()), 6)})
    return rows


def make_events(news, ar, ar_oc, calendar, signals=SIGNALS):
    """One event per firm and trading day (mean sentiment), with its AR on each day."""
    news = news.copy()
    news["k0"] = calendar.searchsorted(pd.to_datetime(news["date_ny"]), side="left")
    news = news[news["k0"] < len(calendar)]
    ev = news.groupby(["ticker", "k0"]).agg(n_headlines=("news_id", "size"),
                                            **{s: (s, "mean") for s in signals}).reset_index()
    ev["date"] = calendar[ev["k0"]]
    ev["quarter"] = ev["date"].dt.to_period("Q")
    col = {t: i for i, t in enumerate(ar.columns)}
    arr = ar.to_numpy()
    for day in DAYS:
        pos = ev["k0"].to_numpy() + day
        ok = (pos >= 0) & (pos < len(calendar)) & ev["ticker"].isin(col).to_numpy()
        vals = np.full(len(ev), np.nan)
        vals[ok] = arr[pos[ok], ev.loc[ok, "ticker"].map(col).to_numpy()]
        ev[f"ar_{day}"] = vals
    # Day +1 from the open: tradable for every headline dated on or before day 0
    pos = ev["k0"].to_numpy() + 1
    ok = (pos < len(calendar)) & ev["ticker"].isin(col).to_numpy()
    vals = np.full(len(ev), np.nan)
    vals[ok] = ar_oc.reindex(columns=ar.columns).to_numpy()[pos[ok], ev.loc[ok, "ticker"].map(col).to_numpy()]
    ev["ar_1oc"] = vals
    return ev


def ic_table(ev, signals=SIGNALS):
    """IC per quarter and its summary, for all years and for the years after training."""
    ic_rows, ic_q = [], []
    for period, start in (("2009-2020", None), (f"{OOS_START[:4]}-{config.END_DATE[:4]}", OOS_START)):
        for s in signals:
            for day in DAYS + ["1oc"]:
                by_q = information_coefficients(ev, s, day, start)
                ic_q.append(by_q.assign(signal=s, day=day, period=period))
                ic_rows.append({"period": period, "signal": s, "day": day, **summarise_ic(by_q)})
    return pd.DataFrame(ic_rows), pd.concat(ic_q)


def plot_event_study(es, suffix, note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"positive": "#257de0", "neutral": "#9a9a9a", "negative": "#f47230"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (group, g) in enumerate(es.groupby("group", sort=False)):
        x = g["day"] + (k - 1) * 0.08
        ax.errorbar(x, g["mean_ar_bp"], yerr=1.96 * g["se_bp"], fmt="o-", color=colours[group],
                    linewidth=2, markersize=5, capsize=0, label=f"{group} headlines")
    ax.axhline(0, color="#7a7a7a", linewidth=0.8)
    ax.axvline(0.5, color="#c8c8c8", linewidth=0.8, linestyle="--")
    ax.set_xticks(DAYS)
    ax.set_xticklabels(["-1\nbefore", "0\nsame day", "+1\nnext day", "+2\nday after"])
    ax.set_ylabel("Mean abnormal return, basis points (95 % CI)")
    ax.set_title(f"Abnormal returns around the news, by DistilBERT sentiment (2009-2020){note}", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / f"10_event_study{suffix}.png", dpi=200)
    plt.close(fig)


# ---- Main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 10: sentiment and returns")
    parser.add_argument("--exclude-price-moves", action="store_true",
                        help="robustness: leave out headlines that report a price move")
    parser.add_argument("--rescore", action="store_true",
                        help="score the headlines again even if headline_scores.parquet exists")
    args = parser.parse_args()
    suffix, note = ("_no_price_moves", ", without price-move headlines") if args.exclude_price_moves else ("", "")

    scored = config.PROCESSED_DIR / "headline_scores.parquet"
    if scored.exists() and not args.rescore:
        news = pd.read_parquet(scored)                 # reuse the scores from an earlier run
        print(f"Reusing the sentiment scores in {scored.name} (use --rescore to score again)")
    else:
        news = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet",
                               columns=["news_id", "ticker", "title", "date_ny", "mentions_firm"])
        if config.SAMPLE_ONLY_FIRM_HEADLINES:
            news = news[news["mentions_firm"]].reset_index(drop=True)
        print(f"Scoring {len(news):,} headlines on {device} ...")
        scores = score_headlines([student_text(t) for t in news["title"]])
        news = pd.concat([news, scores], axis=1)
    n_all = len(news)
    if args.exclude_price_moves:
        moves = news["title"].str.lower().str.contains(config.PRICE_MOVE_PATTERN, regex=True)
        news = news[~moves].reset_index(drop=True)
        print(f"Robustness run: left out {int(moves.sum()):,} of {n_all:,} headlines ({moves.mean():.1%}) "
              f"that report a price move")

    ar, ar_oc, calendar, market, bad_prices = abnormal_returns()
    news["k0"] = calendar.searchsorted(pd.to_datetime(news["date_ny"]), side="left")
    news = news[news["k0"] < len(calendar)].copy()
    news["day0"] = calendar[news["k0"]]
    if not args.exclude_price_moves:
        news.drop(columns=["k0", "day0"], errors="ignore").to_parquet(scored, index=False)

    ev = make_events(news, ar, ar_oc, calendar)
    print(f"{len(ev):,} firm-days with news; benchmark {market}")

    # 1. Information coefficients
    ic, ic_q = ic_table(ev)
    ic.to_csv(config.OUTPUT_DIR / f"10_ic{suffix}.csv", index=False)
    ic_q.to_csv(config.OUTPUT_DIR / f"10_ic_by_quarter{suffix}.csv", index=False)

    # 2. Event study with DistilBERT groups
    ev["group"] = np.select([ev["distilbert"] > 1 / 3, ev["distilbert"] < -1 / 3], ["positive", "negative"],
                            "neutral")
    es = []
    for group in ("positive", "neutral", "negative"):
        g = ev[ev["group"] == group]
        for day in DAYS:
            x = g[f"ar_{day}"].dropna() * 1e4
            es.append({"group": group, "day": day, "n": len(x), "mean_ar_bp": round(x.mean(), 2),
                       "se_bp": round(x.std(ddof=1) / np.sqrt(len(x)), 2)})
    es = pd.DataFrame(es)
    es.to_csv(config.OUTPUT_DIR / f"10_event_study{suffix}.csv", index=False)
    plot_event_study(es, suffix, note)

    # 3. Granger on the firm-day panel (no news = S of 0)
    long = ar.stack(future_stack=True).rename("ar").reset_index()
    long.columns = ["date", "ticker", "ar"]
    long = long.dropna(subset=["ar"])
    # Only the news period: outside it there are no headlines, so S would be 0 by
    # construction and would dilute the test (found 16 Dec 2026, rerun).
    long = long[long["date"].between(pd.Timestamp(config.START_DATE), pd.Timestamp(config.END_DATE))]
    daily = ev.assign(date=calendar[ev["k0"]])[["ticker", "date"] + SIGNALS]
    panel = long.merge(daily, on=["ticker", "date"], how="left").fillna({s: 0.0 for s in SIGNALS})
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    gr = pd.DataFrame([r for s in ("tfidf_lr", "distilbert") for lags in (1, 3, 5) for r in granger(panel, s, lags)])
    gr.to_csv(config.OUTPUT_DIR / f"10_granger{suffix}.csv", index=False)

    # Print the main tables
    show = ic.pivot_table(index=["period", "signal"], columns="day", values="ic_direction")
    show_t = ic.pivot_table(index=["period", "signal"], columns="day", values="ic_direction_t")
    print("\nIC, direction: S vs AR (mean over quarters), with t-values")
    print(show.round(3).astype(str).add(" (t ").add(show_t.round(1).astype(str)).add(")").to_string())
    show = ic.pivot_table(index=["period", "signal"], columns="day", values="ic_size")
    show_t = ic.pivot_table(index=["period", "signal"], columns="day", values="ic_size_t")
    print("\nIC, size: |S| vs |AR|")
    print(show.round(3).astype(str).add(" (t ").add(show_t.round(1).astype(str)).add(")").to_string())
    print("\nEvent study, DistilBERT groups (mean AR in basis points):")
    print(es.pivot(index="group", columns="day", values="mean_ar_bp").to_string())
    print("\nGranger (p-values; H0: the other series does not help predict):")
    print(gr.pivot_table(index=["signal", "direction"], columns="lags", values="p_value").to_string())

    write_log(config.OUTPUT_DIR / f"10_returns_log{suffix}.json",
              {"n_headlines_scored": n_all, "n_headlines_used": len(news),
               "excluded_price_moves": bool(args.exclude_price_moves), "prices_set_missing": bad_prices, "n_firm_days": len(ev), "benchmark": market,
               "event_groups": ev["group"].value_counts().to_dict(),
               "ic": ic.to_dict("records"), "granger": gr.to_dict("records"),
               "min_events_per_quarter": MIN_EVENTS_PER_QUARTER})


if __name__ == "__main__":
    main()
