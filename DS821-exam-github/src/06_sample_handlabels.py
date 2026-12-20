"""
Step 06: Draw the headlines to label by hand, and build the pool for LLM labels.

Course link: L1 s. 10 and L7 s. 19 (hand labels to measure agreement), L4 s. 27
(a model can recognise the era of a text: training period vs later years).

Input:  data/processed/news_clean.parquet
Output: data/processed/handlabels_dev.xlsx  and .csv   (config.N_DEV rows)
        data/processed/handlabels_test.xlsx and .csv   (config.N_TEST rows)
        data/processed/llm_pool.parquet                (candidates for LLM labels)
        outputs/06_leak_examples.csv
        outputs/06_sample_handlabels_log.json

Which headlines
  With config.SAMPLE_ONLY_FIRM_HEADLINES, only headlines that name their firm
  (mentions_firm from step 05) are sampled, for the hand labels and the LLM pool.

Hand-label sample
  Stratified by year: the same number of headlines from every year, so the test
  set covers the whole period, not just the years with most news. Fixed seed.
  The label files show only id, ticker, date and headline, plus an empty
  'label' column (a dropdown in the .xlsx) and a 'comment' column.
  DEV is for tuning prompts and thresholds. TEST stays untouched until the
  final evaluation. Both cover all years, so the test set can also be split
  into the training period (up to config.TRAIN_END) and the years after it.

LLM pool
  Headlines up to config.TRAIN_END (training period), minus every hand-labelled
  headline, minus near-copies of them. Near-copies are found with TF-IDF cosine
  similarity >= config.LEAK_COSINE between each hand-labelled headline and the
  pool. Without this check, a student model could be trained on (a copy of) a
  test headline, and its test score would be too high.

Run:  python src/06_sample_handlabels.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from text_utils import write_log


def stratified_sample(df, n, seed):
    """Draw n rows with (about) the same number from every year.

    A year with too few headlines gives what it has, and the shortfall is
    drawn at random from the other years, so the sample always has n rows.
    """
    years = sorted(df["year"].unique())
    per_year = int(np.ceil(n / len(years)))
    parts = [g.sample(min(per_year, len(g)), random_state=seed) for _, g in df.groupby("year")]
    sample = pd.concat(parts)
    if len(sample) < n:
        rest = df.drop(index=sample.index)
        sample = pd.concat([sample, rest.sample(min(n - len(sample), len(rest)), random_state=seed)])
    return sample.sample(min(n, len(sample)), random_state=seed)  # trim to exactly n


def save_label_file(df, stem):
    """Save a label file as CSV and as .xlsx with a dropdown in the label column."""
    out = df[["news_id", "ticker", "date_ny", "title"]].copy()
    out["date_ny"] = out["date_ny"].dt.date
    out["label"] = ""
    out["comment"] = ""
    out.to_csv(config.PROCESSED_DIR / f"{stem}.csv", index=False)

    xlsx = config.PROCESSED_DIR / f"{stem}.xlsx"
    out.to_excel(xlsx, index=False)
    wb = load_workbook(xlsx)
    ws = wb.active
    dv = DataValidation(type="list", formula1='"' + ",".join(config.LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(out) + 1}")
    ws.column_dimensions["D"].width = 90
    ws.column_dimensions["F"].width = 40
    ws.freeze_panes = "A2"
    wb.save(xlsx)
    print(f"Saved {stem}.csv and {stem}.xlsx ({len(out)} rows)")


def leak_check(labelled, pool):
    """Return pool positions that are near-copies of a hand-labelled headline."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    vec.fit(pd.concat([labelled["title_norm"], pool["title_norm"]]))
    A = vec.transform(labelled["title_norm"])        # rows are L2-normalised,
    B = vec.transform(pool["title_norm"])            # so A @ B.T is cosine
    leaked, examples = set(), []
    for start in range(0, B.shape[0], 50_000):       # chunks keep memory low
        sims = (A @ B[start:start + 50_000].T).tocoo()
        hit = sims.data >= config.LEAK_COSINE
        for i, j, s in zip(sims.row[hit], sims.col[hit], sims.data[hit]):
            leaked.add(start + j)
            examples.append({"labelled_title": labelled["title"].iloc[i],
                             "pool_title": pool["title"].iloc[start + j], "cosine": round(float(s), 3)})
    return leaked, pd.DataFrame(examples)


def main():
    df = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet")
    n_all = len(df)
    if config.SAMPLE_ONLY_FIRM_HEADLINES:
        df = df[df["mentions_firm"]].reset_index(drop=True)
        print(f"Using the {len(df):,} of {n_all:,} headlines that name their firm "
              f"(config.SAMPLE_ONLY_FIRM_HEADLINES)")

    hand = stratified_sample(df, config.N_DEV + config.N_TEST, config.SEED)
    hand = hand.sample(frac=1, random_state=config.SEED)             # shuffle before split
    dev, test = hand.iloc[:config.N_DEV], hand.iloc[config.N_DEV:]
    save_label_file(dev, "handlabels_dev")
    save_label_file(test, "handlabels_test")

    train_period = df["date_ny"] <= pd.Timestamp(config.TRAIN_END)
    pool = df[train_period & ~df["news_id"].isin(hand["news_id"])].reset_index(drop=True)
    leaked, examples = leak_check(hand, pool)
    examples.to_csv(config.OUTPUT_DIR / "06_leak_examples.csv", index=False)
    pool = pool.drop(index=list(leaked)).reset_index(drop=True)
    pool.drop(columns=["title_norm"]).to_parquet(config.PROCESSED_DIR / "llm_pool.parquet", index=False)
    print(f"LLM pool: {len(pool):,} headlines (removed {len(leaked)} near-copies of labelled ones)")

    write_log(config.OUTPUT_DIR / "06_sample_handlabels_log.json", {
        "only_firm_headlines": config.SAMPLE_ONLY_FIRM_HEADLINES,
        "headlines_all": n_all, "headlines_sampled_from": len(df),
        "n_dev": len(dev), "n_test": len(test),
        "hand_per_year": hand["year"].value_counts().sort_index().to_dict(),
        "hand_per_ticker": hand["ticker"].value_counts().to_dict(),
        "train_end": config.TRAIN_END,
        "pool_before_leak_check": len(pool) + len(leaked),
        "removed_as_leaks": len(leaked),
        "pool_final": len(pool),
        "leak_cosine_threshold": config.LEAK_COSINE,
    })


if __name__ == "__main__":
    main()
