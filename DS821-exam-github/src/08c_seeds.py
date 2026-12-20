"""
Step 08c: How much does DistilBERT vary from one training run to the next?

Course link: L3 s. 35-42 and coding challenge 3 (fine-tuning DistilBERT),
L4 (report uncertainty, not only a point estimate).

Why
  Steps 08 and 08b trained each DistilBERT once, with one random seed. Fine-
  tuning can vary between runs (the random order of the batches and the new
  classification layer), so a gap of one or two points between two students
  could be noise. Two claims rest on single runs:
    - DistilBERT reaches 95 % of the teacher's macro-F1 (step 09), and
    - 9,488 teacher labels are no better than 4,500 on my labels (step 08b).
  Here DistilBERT is trained again with new seeds on exactly the same data, and
  the spread is reported.

Design (decided before the run, 17 Dec 2026, and reported whatever the result)
  - Same data, split, settings and order of rows as steps 08 and 08b; only the
    seed changes (SEEDS below). The main students are not replaced.
  - Each run is scored on my 300 frozen test labels and on the 499 validation
    headlines against the teacher. The main runs of steps 08 and 08b are scored
    again from their saved models and listed as seed "main".
  - Per training size: mean, standard deviation, min and max over all runs; and
    per seed the paired change from 4,500 to all labels.
  - Per run, the paired bootstrap gap in macro-F1 to the teacher and to FinBERT,
    exactly as in step 09 (the predictions are saved, so this can be checked).

Input:  as step 08b (llm_labels.parquet, llm_labels_extra.parquet), the frozen
        test labels (via step 09), data/models/distilbert and
        data/models/extended/distilbert_<n>
Output: outputs/08c_seeds.csv, outputs/08c_seeds_log.json,
        data/processed/08c_test_predictions.parquet (every run's test labels)

Run (Colab, T4 GPU, about 10 minutes):  python src/08c_seeds.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

LABELS = config.LABELS
SEEDS = [config.SEED + 100, config.SEED + 101]     # fixed before any run


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(step08, step09, tok, bert, gold_texts, gold_y, val_texts, val_y, teacher, finbert):
    """Scores on my labels, paired gaps to the teacher and to FinBERT (bootstrap as in
    step 09), and macro-F1 against the teacher on validation. Returns (scores, predictions)."""
    p = np.array([LABELS[i] for i in step08.bert_predict(tok, bert, gold_texts)], dtype=object)
    pv = step08.bert_predict(tok, bert, val_texts)
    neg = gold_y == "negative"
    vs_t = step09.bootstrap(gold_y, p, ref=teacher)
    vs_f = step09.bootstrap(gold_y, p, ref=finbert)
    return ({"test_macro_f1": round(f1_score(gold_y, p, average="macro", labels=LABELS), 3),
             "test_accuracy": round(float((p == gold_y).mean()), 3),
             "test_negative_recall": round(float((p[neg] == "negative").mean()), 3),
             "gap_to_teacher": vs_t["f1_gap_to_teacher"], "gap_teacher_lo": vs_t["f1_gap_lo"],
             "gap_teacher_hi": vs_t["f1_gap_hi"],
             "gap_to_finbert": vs_f["f1_gap_to_teacher"], "gap_finbert_lo": vs_f["f1_gap_lo"],
             "gap_finbert_hi": vs_f["f1_gap_hi"],
             "val_macro_f1_vs_teacher": round(f1_score(val_y, pv, average="macro"), 3)}, p)


def main():
    step08 = load_step("08_train_students.py", "step08")
    step08b = load_step("08b_more_labels.py", "step08b")
    step09 = load_step("09_evaluate.py", "step09")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # Exactly the data of steps 08 and 08b
    df = step08.load_data()
    train, val = step08.split_by_title(df)
    extra, _ = step08b.load_extra(set(val["title_norm"]))
    Xtr = train["text"].tolist() + extra["text"].tolist()
    ytr = np.concatenate([train["y"].to_numpy(), extra["y"].to_numpy()])
    Xva, yva = val["text"].tolist(), val["y"].to_numpy()
    n_main, n_all = len(train), len(Xtr)
    print(f"Training sizes {n_main:,} and {n_all:,}; validation {len(Xva):,}; seeds {SEEDS}")

    gold = step09.load_gold()
    t7 = pd.read_parquet(config.PROCESSED_DIR / "llm_test.parquet")[["news_id", "llm_label"]]
    fb = pd.read_parquet(config.PROCESSED_DIR / "test_predictions.parquet")[["news_id", "finbert"]]
    gold = gold.merge(t7, on="news_id", how="left").merge(fb, on="news_id", how="left")
    assert gold["llm_label"].notna().all() and gold["finbert"].notna().all(), "run steps 07 and 09 first"
    gold_texts = [student_text(t) for t in gold["title"]]
    gold_y = gold["gold"].to_numpy().astype(object)
    teacher = gold["llm_label"].to_numpy().astype(object)
    finbert = gold["finbert"].to_numpy().astype(object)
    preds = gold[["news_id", "gold"]].copy()
    ctx = (gold_texts, gold_y, Xva, yva, teacher, finbert)

    rows = []
    # The main runs, from their saved models
    saved = {n_main: config.MODELS_DIR / "distilbert", n_all: config.MODELS_DIR / "extended" / f"distilbert_{n_all}"}
    for n, path in saved.items():
        if path.exists():
            tok = AutoTokenizer.from_pretrained(path)
            bert = AutoModelForSequenceClassification.from_pretrained(path).to(step08.device)
            r, p = score(step08, step09, tok, bert, *ctx)
            rows.append({"n_train": n, "seed": "main", **r})
            preds[f"n{n}_main"] = p
        else:
            print(f"Saved model missing, main run left out: {path}")

    # New runs
    for seed in SEEDS:
        for n in (n_main, n_all):
            t0 = time.time()
            tok, bert = step08.train_bert(Xtr[:n], ytr[:n], seed=seed)
            r, p = score(step08, step09, tok, bert, *ctx)
            r = {"n_train": n, "seed": seed, **r, "train_minutes": round((time.time() - t0) / 60, 1)}
            rows.append(r)
            preds[f"n{n}_seed{seed}"] = p
            print(f"  seed {seed}, n {n:,}: test macro-F1 {r['test_macro_f1']:.3f}, "
                  f"validation vs teacher {r['val_macro_f1_vs_teacher']:.3f}")
            del bert

    runs = pd.DataFrame(rows)
    runs.to_csv(config.OUTPUT_DIR / "08c_seeds.csv", index=False)
    preds.to_parquet(config.PROCESSED_DIR / "08c_test_predictions.parquet", index=False)
    metrics = ["test_macro_f1", "test_accuracy", "test_negative_recall", "val_macro_f1_vs_teacher"]
    summary = runs.groupby("n_train")[metrics].agg(["mean", "std", "min", "max", "count"]).round(3)
    flat = summary.copy()
    flat.columns = [f"{m}_{s}" for m, s in flat.columns]

    # Paired by seed: all labels minus 4,500
    wide = runs.pivot(index="seed", columns="n_train", values="test_macro_f1")
    change = (wide[n_all] - wide[n_main]).dropna().round(3) if {n_main, n_all} <= set(wide.columns) else pd.Series()

    print("\nDistilBERT over runs (macro-F1 on my 300 test labels; validation against the teacher):")
    print(summary.to_string())
    print(f"\nChange from {n_main:,} to {n_all:,} labels on my test labels, per seed: {change.to_dict()}")
    print("\nPer run, paired gaps in macro-F1 on my labels (95 % bootstrap intervals):")
    print(runs[["n_train", "seed", "test_macro_f1", "gap_to_teacher", "gap_teacher_lo", "gap_teacher_hi",
                "gap_to_finbert", "gap_finbert_lo", "gap_finbert_hi"]].to_string(index=False))

    write_log(config.OUTPUT_DIR / "08c_seeds_log.json",
              {"seeds": SEEDS, "n_main": n_main, "n_all": n_all, "runs": runs.to_dict("records"),
               "summary": {str(k): v for k, v in flat.to_dict("index").items()},
               "change_all_minus_main_per_seed": {str(k): v for k, v in change.to_dict().items()}})


if __name__ == "__main__":
    main()
