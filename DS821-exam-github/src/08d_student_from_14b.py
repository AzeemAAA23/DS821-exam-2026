"""
Step 08d: Does a student trained on the bigger teacher's labels inherit its gain?

Course link: L7 (distillation: the student learns from the teacher's labels),
L3 and coding challenge 3 (fine-tuning DistilBERT), L4 (uncertainty).

Why
  Step 09d showed that Qwen2.5-14B agrees more with my test labels than the 7B
  teacher (+0.05 macro-F1). The fund does not run the teacher, it runs the
  student. So the question that matters is whether a student trained on 14B
  labels is better than one trained on 7B labels.

Design (decided before the run, 17 Dec 2026, and reported whatever the result)
  - Same headlines, two teachers. The 14B teacher labels the same pool
    headlines as the 7B teacher (step 07 pool with --tag 14b; same sample and
    seed). Both students are trained on exactly the training headlines that
    have a 14B label, in the same order, with the same seeds. The only
    difference between the two students is which teacher labelled the data.
  - Stopping rule: the 14B labels made by Friday 18 Dec 2026, 10:00 are used,
    however many that is (all 4,500 training headlines if the run finishes).
  - Same settings as step 08 (DistilBERT, 2 epochs, lr 3e-5, batch 16), three
    seeds as in step 08c. Validation headlines are not used for training.
  - Scored on my 300 frozen test labels. Per seed, the paired bootstrap gap
    (14B student - 7B student); and one test over all seeds: the gap in
    macro-F1 averaged over the three seeds, bootstrapped over the headlines.

Input:  llm_labels.parquet (7B), llm_labels_14b.parquet (14B), the frozen test
        labels and test_predictions.parquet (via step 09, for FinBERT)
Output: outputs/08d_student_from_14b.csv, outputs/08d_student_from_14b_log.json,
        data/processed/08d_test_predictions.parquet

Run (Colab, GPU, about 1-2 minutes per model):  python src/08d_student_from_14b.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

LABELS = config.LABELS
SEEDS = [config.SEED, config.SEED + 100, config.SEED + 101]   # as in steps 08 and 08c
TAG = "14b"


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f1(y, p):
    return f1_score(y, p, average="macro", labels=LABELS)


def mean_gap_over_seeds(y, p_new, p_old, n=config.N_BOOT, seed=config.SEED):
    """Macro-F1 gap (new - old), averaged over seeds, with a bootstrap over headlines.
    p_new, p_old: lists of prediction arrays, one per seed, in the same seed order."""
    def gap(idx):
        return np.mean([f1(y[idx], a[idx]) - f1(y[idx], b[idx]) for a, b in zip(p_new, p_old)])
    all_idx = np.arange(len(y))
    point = gap(all_idx)
    rng = np.random.default_rng(seed)
    draws = [gap(rng.integers(0, len(y), len(y))) for _ in range(n)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(point, 3), round(lo, 3), round(hi, 3)


def main():
    step08 = load_step("08_train_students.py", "step08")
    step09 = load_step("09_evaluate.py", "step09")

    # The training headlines of step 08 (same exclusions, split and order)
    df = step08.load_data()
    train, _ = step08.split_by_title(df)

    path14 = config.PROCESSED_DIR / f"llm_labels_{TAG}.parquet"
    if not path14.exists():
        sys.exit(f"{path14.name} is missing. Run: python src/07_llm_labels.py pool "
                 f"--model Qwen/Qwen2.5-14B-Instruct --tag {TAG} --batch 2")
    l14 = pd.read_parquet(path14)[["news_id", "llm_label"]].rename(columns={"llm_label": "label_14b"})
    l7_all = pd.read_parquet(config.PROCESSED_DIR / "llm_labels.parquet")["news_id"]
    assert set(l14["news_id"]) <= set(l7_all), "14B labelled headlines that the 7B teacher did not"

    common = train.merge(l14, on="news_id", how="inner")      # keeps the order of train
    n = len(common)
    print(f"Training headlines with a 14B label: {n:,} of {len(train):,}")
    if n < 500:
        sys.exit("Fewer than 500 training headlines have a 14B label; too few to train on.")
    texts = common["text"].tolist()
    y7 = common["y"].to_numpy()
    y14 = common["label_14b"].map(step08.LABEL_ID).to_numpy()
    lab7 = np.array([LABELS[i] for i in y7], dtype=object)
    lab14 = common["label_14b"].to_numpy().astype(object)
    teachers = {"agree": round(float((lab7 == lab14).mean()), 3),
                "kappa": round(cohen_kappa_score(lab7, lab14, labels=LABELS), 3),
                "shares_7b": pd.Series(lab7).value_counts(normalize=True).reindex(LABELS, fill_value=0).round(3).to_dict(),
                "shares_14b": pd.Series(lab14).value_counts(normalize=True).reindex(LABELS, fill_value=0).round(3).to_dict()}
    print(f"The two teachers on these headlines: agree {teachers['agree']}, kappa {teachers['kappa']}")

    gold = step09.load_gold()
    fb = pd.read_parquet(config.PROCESSED_DIR / "test_predictions.parquet")[["news_id", "finbert"]]
    gold = gold.merge(fb, on="news_id", how="left")
    y_gold = gold["gold"].to_numpy().astype(object)
    finbert = gold["finbert"].to_numpy().astype(object)
    gold_texts = [student_text(t) for t in gold["title"]]
    neg = y_gold == "negative"

    rows, preds = [], gold[["news_id", "gold"]].copy()
    p_by = {"7b": [], "14b": []}
    for seed in SEEDS:
        for teacher, y in (("7b", y7), ("14b", y14)):
            t0 = time.time()
            tok, bert = step08.train_bert(texts, y, seed=seed)
            p = np.array([LABELS[i] for i in step08.bert_predict(tok, bert, gold_texts)], dtype=object)
            del bert
            vs_fb = step09.bootstrap(y_gold, p, ref=finbert)
            rows.append({"teacher": teacher, "seed": seed, "n_train": n,
                         "test_macro_f1": round(f1(y_gold, p), 3),
                         "test_accuracy": round(float((p == y_gold).mean()), 3),
                         "test_negative_recall": round(float((p[neg] == "negative").mean()), 3),
                         "gap_to_finbert": vs_fb["f1_gap_to_teacher"], "gap_finbert_lo": vs_fb["f1_gap_lo"],
                         "gap_finbert_hi": vs_fb["f1_gap_hi"],
                         "train_minutes": round((time.time() - t0) / 60, 1)})
            preds[f"{teacher}_seed{seed}"] = p
            p_by[teacher].append(p)
            print(f"  seed {seed}, labels from {teacher}: test macro-F1 {rows[-1]['test_macro_f1']:.3f}")

    runs = pd.DataFrame(rows)
    # Per seed: 14B student against the 7B student of the same seed (paired bootstrap)
    per_seed = []
    for seed, a, b in zip(SEEDS, p_by["14b"], p_by["7b"]):
        r = step09.bootstrap(y_gold, a, ref=b)
        per_seed.append({"seed": seed, "gap_14b_minus_7b": r["f1_gap_to_teacher"],
                         "gap_lo": r["f1_gap_lo"], "gap_hi": r["f1_gap_hi"]})
    per_seed = pd.DataFrame(per_seed)
    mean_gap = mean_gap_over_seeds(y_gold, p_by["14b"], p_by["7b"])

    runs.to_csv(config.OUTPUT_DIR / "08d_student_from_14b.csv", index=False)
    preds.to_parquet(config.PROCESSED_DIR / "08d_test_predictions.parquet", index=False)
    summary = runs.groupby("teacher")[["test_macro_f1", "test_accuracy", "test_negative_recall"]].agg(
        ["mean", "min", "max"]).round(3)

    print(f"\nStudents trained on the same {n:,} headlines, labelled by each teacher "
          f"(my 300 test labels):")
    print(summary.to_string())
    print("\nPer seed, 14B student - 7B student (paired bootstrap, 95 %):")
    print(per_seed.to_string(index=False))
    print(f"\nAveraged over the three seeds: {mean_gap[0]:+.3f} [{mean_gap[1]:+.3f}, {mean_gap[2]:+.3f}]")
    print("\nEach run against FinBERT:")
    print(runs[["teacher", "seed", "test_macro_f1", "gap_to_finbert", "gap_finbert_lo",
                "gap_finbert_hi"]].to_string(index=False))

    write_log(config.OUTPUT_DIR / "08d_student_from_14b_log.json",
              {"n_train": n, "n_train_split": len(train), "seeds": SEEDS, "teachers_on_train": teachers,
               "runs": runs.to_dict("records"), "per_seed": per_seed.to_dict("records"),
               "mean_gap_14b_minus_7b": {"gap": mean_gap[0], "lo": mean_gap[1], "hi": mean_gap[2]}})


if __name__ == "__main__":
    main()
