"""
Step 07b: Check the LLM-labelled training data before any student is trained.

Input:  data/processed/llm_labels.parquet   (teacher labels, step 07 pool)
        data/processed/news_clean.parquet   (dates, tickers, mention flag)
        data/processed/handlabels_dev.csv / handlabels_test.csv  (ids and titles only)
        outputs/07_llm_pool_log.json, outputs/07_llm_dev_log_final.json
Output: outputs/07b_check_training_data_log.json
        data/processed/train_exclude_ids.csv  (near-copies of dev/test, left out in 08)
        outputs/07b_label_examples.csv      (20 random labelled headlines to read)

Why
  The students learn only from these labels. An error here carries into every
  later number, so we check the data the way Lecture 6 asks for linked data:
  count, look for leaks, and read a sample by hand ("fluent, confident and
  wrong: always validate a sample by hand", L6 s. 28).

What is checked (each line prints OK or CHECK)
  1. Size and completeness: number of labels, unique ids, missing values, and the
     probability mass on the three label words.
  2. Same prompt: the pool run used the frozen prompt from the last dev run.
  3. Period and sample: every headline is in the training period (up to
     config.TRAIN_END) and names its firm.
  4. Leaks into the hand-labelled sets: no shared id, no identical normalised
     title, and no near-copy (TF-IDF cosine >= config.LEAK_COSINE). Borderline
     near-copies are written to train_exclude_ids.csv and left out in step 08.
  5. Repeats inside the training data: identical titles. They matter for the
     train/validation split in step 08: copies must stay on the same side, or
     the validation score is too high.
  6. Same title, several tickers: the teacher sees the ticker, a student that
     reads only the title does not.
  7. Spread over years and tickers, and the label shares.
  8. Teacher confidence: the gap between the two most likely labels.
  9. Text: HTML leftovers such as &amp;, very short titles (clean lightly, L2 s. 29).

The test hand labels are not read: only their ids and titles are used.
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import normalize_title, write_log  # noqa: E402

HTML_LEFTOVER = re.compile(r"&(?:amp|quot|apos|lt|gt|#\d+|#x[0-9a-f]+);", re.IGNORECASE)


def status(ok, text):
    print(f"  {'OK   ' if ok else 'CHECK'}  {text}")
    return bool(ok)


def max_cosine(a_titles, b_titles, chunk=2000):
    """For each title in a: the highest TF-IDF cosine to any title in b, and which one."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    vec.fit(pd.concat([a_titles, b_titles]))
    A, B = vec.transform(a_titles), vec.transform(b_titles)
    best, match = np.zeros(A.shape[0]), np.zeros(A.shape[0], dtype=int)
    for s in range(0, B.shape[0], chunk):
        sims = (A @ B[s:s + chunk].T).toarray()
        better = sims.max(axis=1) > best
        match[better] = sims.argmax(axis=1)[better] + s
        best = np.maximum(best, sims.max(axis=1))
    return best, match


def read_log(name):
    p = config.OUTPUT_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    labels = pd.read_parquet(config.PROCESSED_DIR / "llm_labels.parquet")
    news = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet",
                           columns=["news_id", "date_ny", "year", "mentions_firm", "title_norm"])
    hand = pd.concat([pd.read_csv(config.PROCESSED_DIR / f"handlabels_{s}.csv",
                                  usecols=["news_id", "title"]).assign(set=s) for s in ("dev", "test")])
    df = labels.merge(news, on="news_id", how="left")
    probs = [f"p_{lab}" for lab in config.LABELS]
    log, ok = {}, []

    print("\n1. Size and completeness")
    log["n_labels"] = len(df)
    ok.append(status(len(df) == config.N_LLM_LABELS,
                     f"{len(df):,} labels (target {config.N_LLM_LABELS:,})"))
    ok.append(status(df["news_id"].is_unique, "every headline labelled once"))
    n_missing = int(df[probs + ["llm_label"]].isna().any(axis=1).sum())
    ok.append(status(n_missing == 0, f"{n_missing} rows with missing probabilities or label"))
    ok.append(status(df["date_ny"].notna().all(), "every label matches a headline in news_clean"))
    mass = df["label_mass"]
    log["label_mass"] = {"min": round(float(mass.min()), 3), "median": round(float(mass.median()), 3),
                         "share_below_0.9": round(float((mass < 0.9).mean()), 4)}
    ok.append(status((mass < 0.9).mean() < 0.01,
                     f"probability on the three label words: median {mass.median():.3f}, "
                     f"{(mass < 0.9).mean():.1%} of rows below 0.9"))

    print("\n2. Same prompt as the frozen dev run")
    pool_sha = read_log("07_llm_pool_log.json").get("prompt_sha1")
    dev_sha = (read_log("07_llm_dev_log_final.json") or read_log("07_llm_dev_log.json")).get("prompt_sha1")
    log["prompt_sha1"] = {"pool_last_run": pool_sha, "dev_final": dev_sha}
    ok.append(status(pool_sha is not None and pool_sha == dev_sha,
                     f"prompt fingerprint pool {pool_sha} vs dev {dev_sha}"))

    print("\n3. Period and sample")
    late = int((df["date_ny"] > pd.Timestamp(config.TRAIN_END)).sum())
    ok.append(status(late == 0, f"{late} headlines after the training period ({config.TRAIN_END})"))
    if config.SAMPLE_ONLY_FIRM_HEADLINES:
        n_not = int((~df["mentions_firm"].astype(bool)).sum())
        ok.append(status(n_not == 0, f"{n_not} headlines that do not name their firm"))

    print("\n4. Leaks into the hand-labelled sets")
    shared_id = int(df["news_id"].isin(hand["news_id"]).sum())
    ok.append(status(shared_id == 0, f"{shared_id} shared headline ids with dev/test"))
    hand["title_norm"] = hand["title"].map(normalize_title)
    same_title = int(df["title_norm"].isin(set(hand["title_norm"])).sum())
    ok.append(status(same_title == 0, f"{same_title} identical normalised titles in dev/test"))
    best, match = max_cosine(df["title_norm"].reset_index(drop=True), hand["title_norm"].reset_index(drop=True))
    near_rows = df.reset_index(drop=True)[best >= config.LEAK_COSINE]
    near = len(near_rows)
    log["leaks"] = {"shared_id": shared_id, "same_title": same_title, "near_copies": near,
                    "max_cosine": round(float(best.max()), 3)}
    # Step 06 removed near-copies with a TF-IDF fitted on the whole pool. Here the
    # vocabulary is the 5,000 labels only, so a borderline pair can cross 0.8.
    # Such rows are written to a file and left out of training in step 08.
    excl = pd.DataFrame({"news_id": near_rows["news_id"], "title": near_rows["title"],
                         "hand_title": hand["title"].iloc[match[best >= config.LEAK_COSINE]].values,
                         "hand_set": hand["set"].iloc[match[best >= config.LEAK_COSINE]].values,
                         "cosine": best[best >= config.LEAK_COSINE].round(3)})
    excl.to_csv(config.PROCESSED_DIR / "train_exclude_ids.csv", index=False)
    ok.append(status(near <= 10, f"{near} near-copies (cosine >= {config.LEAK_COSINE}); highest cosine "
                                 f"{best.max():.2f}; excluded from training in step 08"))
    for _, r in excl.iterrows():
        print(f"         {r['cosine']:.2f}  pool: {r['title']}\n               {r['hand_set']}:  {r['hand_title']}")

    print("\n5. Repeats inside the training data")
    dup = df["title_norm"].duplicated(keep=False)
    n_groups = df.loc[dup, "title_norm"].nunique()
    conflict = df[dup].groupby("title_norm")["llm_label"].nunique().gt(1).sum()
    log["repeats"] = {"rows_with_a_copy": int(dup.sum()), "titles_repeated": int(n_groups),
                      "repeated_titles_with_different_labels": int(conflict)}
    status(dup.mean() < 0.05, f"{int(dup.sum())} rows ({dup.mean():.1%}) share their title with "
                              f"another row ({n_groups} titles); {conflict} of them got different labels")
    print("         -> step 08 splits train/validation by title, so copies stay together")

    print("\n6. Same title, several tickers")
    multi = df.groupby("title_norm")["ticker"].nunique()
    n_multi = int(multi.gt(1).sum())
    log["titles_with_several_tickers"] = n_multi
    status(n_multi < 0.02 * len(df), f"{n_multi} titles appear for more than one ticker")

    print("\n7. Spread and label shares")
    shares = df["llm_label"].value_counts(normalize=True).round(3).to_dict()
    by_year = df.groupby("year")["llm_label"].value_counts(normalize=True).unstack().round(2)
    by_year.insert(0, "n", df["year"].value_counts().sort_index())
    by_ticker = df["ticker"].value_counts()
    log.update({"label_shares": shares, "per_year": by_year.reset_index().to_dict("records"),
                "per_ticker": by_ticker.to_dict()})
    print(f"  label shares {shares}")
    print(by_year.to_string())
    print(f"  per ticker: min {by_ticker.min()} ({by_ticker.idxmin()}), "
          f"max {by_ticker.max()} ({by_ticker.idxmax()}), {by_ticker.size} tickers")
    status(by_ticker.size == config.N_TICKERS, "all tickers present")
    status(min(shares.get(lab, 0) for lab in config.LABELS) >= 0.1, "every label is at least 10 % of the data")

    print("\n8. Teacher confidence")
    p = np.sort(df[probs].to_numpy(), axis=1)
    margin = p[:, -1] - p[:, -2]
    log["margin"] = {q: round(float(np.quantile(margin, v)), 3)
                     for q, v in [("p10", .1), ("p25", .25), ("median", .5)]}
    log["share_uncertain_margin_below_0.2"] = round(float((margin < 0.2).mean()), 4)
    print(f"  gap between the two most likely labels: median {np.median(margin):.2f}, "
          f"{(margin < 0.2).mean():.1%} of rows below 0.2 (uncertain)")

    print("\n9. Text")
    leftovers = int(df["title"].str.contains(HTML_LEFTOVER).sum())
    short = int((df["title"].str.split().str.len() < config.MIN_TITLE_WORDS).sum())
    log["text"] = {"html_leftovers": leftovers, "short_titles": short,
                   "words_median": float(df["title"].str.split().str.len().median())}
    status(True, f"{leftovers} titles with HTML leftovers such as &amp;; student_text() turns them "
                 f"into {html.unescape('&amp;')!r} for every model and every set (steps 08-10)")
    status(short == 0, f"{short} titles shorter than {config.MIN_TITLE_WORDS} words")

    sample = df.sample(20, random_state=config.SEED)[["ticker", "title", "llm_label"] + probs]
    sample.to_csv(config.OUTPUT_DIR / "07b_label_examples.csv", index=False)
    print("\n20 random labels to read (also in outputs/07b_label_examples.csv):")
    for _, r in sample.iterrows():
        print(f"  {r['llm_label']:8s} [{r['ticker']}] {r['title']}")

    log["all_hard_checks_ok"] = all(ok)
    print(f"\nHard checks: {'all OK' if all(ok) else 'at least one CHECK, see above'}")
    write_log(config.OUTPUT_DIR / "07b_check_training_data_log.json", log)


if __name__ == "__main__":
    main()
