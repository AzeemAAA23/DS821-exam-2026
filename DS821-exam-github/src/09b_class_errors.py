"""
Step 09b: A closer look at the errors, class by class.

Course link: L3 (precision, recall and F1 per class; macro-F1 hides which class
is weak), coding challenge 3 (confusion matrix).

Why
  Macro-F1 averages the three classes. A fund cares most about negative news
  (negative firm-days have larger abnormal returns, step 10), and the test set has only 56 negative
  headlines. This step shows where each model's errors go and whether the
  student loses more on bad news than on good news.

  Added on 17 Dec 2026, after the main results of step 09 were known: a closer
  look at the errors, not a test planned in advance.

What it reports
  - recall, precision and F1 per class for every model
  - the confusion matrix (rows = my label, columns = the model's label)
  - sign reversals: positive called negative or the reverse
  - paired bootstrap of the gap in recall on negative news (resampling the
    negative headlines), teacher - DistilBERT and DistilBERT - FinBERT

Input:  data/processed/test_predictions.parquet (step 09)
Output: outputs/09b_per_class.csv, outputs/09b_confusion.csv,
        outputs/09b_class_errors_log.json

Run after step 09 (CPU, a few seconds):  python src/09b_class_errors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import write_log  # noqa: E402

LABELS = config.LABELS
MODELS = ["teacher", "distilbert", "emb_lr", "tfidf_lr", "nb", "finbert"]
GAPS = [("teacher", "distilbert"), ("distilbert", "finbert")]


def per_class(df, models=MODELS):
    rows = []
    for m in models:
        p, r, f, n = precision_recall_fscore_support(df["gold"], df[m], labels=LABELS, average=None, zero_division=0)
        for lab, pi, ri, fi, ni in zip(LABELS, p, r, f, n):
            rows.append({"model": m, "class": lab, "n_gold": int(ni), "found": int(round(ri * ni)),
                         "precision": round(pi, 3), "recall": round(ri, 3), "f1": round(fi, 3)})
    return pd.DataFrame(rows)


def sign_reversals(df, m):
    """Positive called negative plus negative called positive."""
    return int(((df["gold"] == "positive") & (df[m] == "negative")).sum()
               + ((df["gold"] == "negative") & (df[m] == "positive")).sum())


def recall_gap(df, a, b, cls="negative", n=config.N_BOOT, seed=config.SEED):
    """Recall of a minus recall of b on one class, with a paired bootstrap over
    the headlines of that class (95 % interval)."""
    idx = np.where(df["gold"].to_numpy() == cls)[0]
    pa, pb = df[a].to_numpy() == cls, df[b].to_numpy() == cls
    gap = pa[idx].mean() - pb[idx].mean()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        i = rng.choice(idx, len(idx))
        draws.append(pa[i].mean() - pb[i].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"class": cls, "a": a, "b": b, "n": len(idx), "found_a": int(pa[idx].sum()),
            "found_b": int(pb[idx].sum()), "recall_gap": round(gap, 3),
            "gap_lo": round(lo, 3), "gap_hi": round(hi, 3)}


def main():
    df = pd.read_parquet(config.PROCESSED_DIR / "test_predictions.parquet")
    models = [m for m in MODELS if m in df.columns]

    pc = per_class(df, models)
    pc.to_csv(config.OUTPUT_DIR / "09b_per_class.csv", index=False)

    conf = pd.concat({m: pd.crosstab(df["gold"], df[m]).reindex(index=LABELS, columns=LABELS, fill_value=0)
                      for m in models}, names=["model", "gold"])
    conf.to_csv(config.OUTPUT_DIR / "09b_confusion.csv")

    flips = {m: sign_reversals(df, m) for m in models}
    gaps = [recall_gap(df, a, b) for a, b in GAPS if a in df.columns and b in df.columns]

    print("Recall per class (my label):")
    print(pc.pivot(index="model", columns="class", values="recall").reindex(models).to_string())
    print("\nConfusion matrices (rows = my label, columns = the model's label):")
    for m in models:
        print(f"\n{m}\n{conf.loc[m].to_string()}")
    n_dir = int(df["gold"].isin(["positive", "negative"]).sum())
    print(f"\nSign reversals among my {n_dir} positive or negative headlines: {flips}")
    for g in gaps:
        print(f"Recall on {g['class']} news, {g['a']} - {g['b']}: {g['recall_gap']:+.3f} "
              f"[{g['gap_lo']:+.3f}, {g['gap_hi']:+.3f}]  ({g['found_a']} vs {g['found_b']} of {g['n']})")

    write_log(config.OUTPUT_DIR / "09b_class_errors_log.json",
              {"n_test": len(df), "n_directional": n_dir, "sign_reversals": flips,
               "recall_gaps": gaps, "n_boot": config.N_BOOT, "seed": config.SEED})


if __name__ == "__main__":
    main()
