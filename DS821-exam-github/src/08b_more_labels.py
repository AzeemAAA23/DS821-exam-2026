"""
Step 08b: Would more teacher labels help? The learning curve beyond 4,500.

Course link: L3 s. 35-42 and coding challenge 3 (fine-tuning DistilBERT),
coding challenge 3 (kappa), L7 s. 19 (measure against hand labels).

Why
  In step 08, DistilBERT was still improving at 4,500 training labels. The
  teacher labelled more pool headlines (step 07, mode "extra"). Here the
  students are trained on 4,500 + extra labels and scored on the SAME
  validation set as in step 08, so the learning curve simply continues.
  The main students of steps 08-10 are not replaced: they were chosen before
  these results were seen. This step is an extension that answers the hedge
  fund's question "how many LLM labels are worth paying for?".

Input:  data/processed/llm_labels.parquet and llm_labels_extra.parquet
        data/processed/handlabels_dev.csv / handlabels_test.csv (ids and titles)
        data/processed/handlabels_test_frozen.xlsx (gold, for the test comparison)
        data/models/distilbert, tfidf_lr.joblib (the main students, for comparison)
Output: outputs/08b_learning_curve.csv and .png  (step 08's curve continued)
        outputs/08b_test_comparison.csv          (more labels vs the main students, on my labels)
        data/models/extended/                    (the students trained on all labels)
        outputs/08b_more_labels_log.json

Leaks
  Extra labels are dropped if their title is in the validation set, or if they
  are a near-copy (TF-IDF cosine >= LEAK_COSINE) of a dev or test headline.
"""
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step07b = load_step("07b_check_training_data.py", "step07b")
step08 = load_step("08_train_students.py", "step08")
step09 = load_step("09_evaluate.py", "step09")
LABELS = config.LABELS


def load_extra(val_titles):
    extra = pd.read_parquet(config.PROCESSED_DIR / "llm_labels_extra.parquet")
    news = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet", columns=["news_id", "title_norm", "date_ny"])
    extra = extra.merge(news, on="news_id", how="left")
    n0 = len(extra)
    assert (extra["date_ny"] <= pd.Timestamp(config.TRAIN_END)).all(), "extra label after the training period"
    hand = pd.concat([pd.read_csv(config.PROCESSED_DIR / f"handlabels_{s}.csv", usecols=["news_id", "title"])
                      for s in ("dev", "test")])
    hand_norm = hand["title"].map(step07b.normalize_title)
    best, _ = step07b.max_cosine(extra["title_norm"].reset_index(drop=True), hand_norm.reset_index(drop=True))
    drop = (best >= config.LEAK_COSINE) | extra["title_norm"].isin(set(hand_norm)) | extra["title_norm"].isin(val_titles)
    extra = extra[~drop].reset_index(drop=True)
    use_ticker = config.STUDENT_INPUT == "ticker_title"
    extra["text"] = [student_text(t, k if use_ticker else None) for t, k in zip(extra["title"], extra["ticker"])]
    extra["y"] = extra["llm_label"].map(step08.LABEL_ID)
    extra = extra.sample(frac=1, random_state=config.SEED + 3).reset_index(drop=True)
    return extra, {"extra_labels": n0, "dropped_leaks_or_validation_titles": int(drop.sum()), "used": len(extra)}


def plot(curve, n_main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"nb": "#257de0", "tfidf_lr": "#f47230", "emb_lr": "#00b894", "distilbert": "#f2a600"}
    names = {"nb": "Naive Bayes", "tfidf_lr": "TF-IDF + LR", "emb_lr": "Embeddings + LR", "distilbert": "DistilBERT"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for student, g in curve.groupby("student", sort=False):
        g = g.sort_values("n_train")
        ax.plot(g["n_train"], g["macro_f1"], marker="o", markersize=5, linewidth=2,
                color=colours.get(student), label=names.get(student, student))
    ax.axvline(n_main, color="#c8c8c8", linewidth=1, linestyle="--")
    for txt, ha in ((f"main students ({n_main:,} labels)  ", "right"), ("  with the extra teacher labels", "left")):
        ax.text(n_main, 1.01, txt, transform=ax.get_xaxis_transform(), ha=ha, va="bottom", fontsize=8,
                color="#4a4a4a")
    sizes = sorted(curve["n_train"].unique())
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:,}" for n in sizes], fontsize=8)
    ax.set_xlabel("Teacher labels used for training (log scale)")
    ax.set_ylabel("Macro-F1 against the teacher (validation)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "08b_learning_curve.png", dpi=200)
    plt.close(fig)


def main():
    df = step08.load_data()
    train, val = step08.split_by_title(df)                 # exactly the split of step 08
    extra, leak_log = load_extra(set(val["title_norm"]))
    print(f"Main training {len(train):,}, validation {len(val):,}; extra labels used {len(extra):,} "
          f"(dropped {leak_log['dropped_leaks_or_validation_titles']})")

    Xtr = train["text"].tolist() + extra["text"].tolist()  # main rows first: nested sets
    ytr = np.concatenate([train["y"].to_numpy(), extra["y"].to_numpy()])
    Xva, yva = val["text"].tolist(), val["y"].to_numpy()
    n_main = len(train)
    sizes = sorted({n for n in (n_main, n_main + 2500, n_main + 5000, len(Xtr)) if n_main <= n <= len(Xtr)})
    if len(sizes) < 2:
        sys.exit("No extra labels to add. Run: python src/07_llm_labels.py extra --n 5000")
    log08 = json.loads((config.OUTPUT_DIR / "08_train_students_log.json").read_text())
    C_tfidf, C_emb = log08["C_tfidf_lr"], log08["C_emb_lr"]

    curve = pd.read_csv(config.OUTPUT_DIR / "08_learning_curve.csv")   # step 08, up to 4,500
    new_rows = []
    embed = step08.Embedder(config.EMBED_MODEL)
    E = embed(Xtr)
    Eva = embed(Xva)
    from sklearn.linear_model import LogisticRegression
    out_dir = config.MODELS_DIR / "extended"
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in sizes[1:]:                                    # sizes[0] is step 08's last point
        print(f"n = {n:,}")
        nb = step08.make_nb().fit(Xtr[:n], ytr[:n])
        tf = step08.make_tfidf_lr(C_tfidf).fit(Xtr[:n], ytr[:n])
        em = LogisticRegression(C=C_emb, max_iter=2000).fit(E[:n], ytr[:n])
        tok, bert = step08.train_bert(Xtr[:n], ytr[:n])
        for student, pred in (("nb", nb.predict(Xva)), ("tfidf_lr", tf.predict(Xva)),
                              ("emb_lr", em.predict(Eva)), ("distilbert", step08.bert_predict(tok, bert, Xva))):
            new_rows.append({"student": student, "n_train": n, **step08.agreement(yva, pred)})
    joblib.dump(tf, out_dir / f"tfidf_lr_{n}.joblib")
    bert.save_pretrained(out_dir / f"distilbert_{n}")
    tok.save_pretrained(out_dir / f"distilbert_{n}")

    full = pd.concat([curve, pd.DataFrame(new_rows)], ignore_index=True)
    full.to_csv(config.OUTPUT_DIR / "08b_learning_curve.csv", index=False)
    plot(full, n_main)

    # On MY test labels: the largest students vs the main ones (paired bootstrap)
    gold = step09.load_gold()
    texts = [student_text(t) for t in gold["title"]]
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    main_tok = AutoTokenizer.from_pretrained(config.MODELS_DIR / "distilbert")
    main_bert = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR / "distilbert").to(step08.device)
    main_tf = joblib.load(config.MODELS_DIR / "tfidf_lr.joblib")
    preds = {
        f"distilbert_{n_main}": [LABELS[i] for i in step08.bert_predict(main_tok, main_bert, texts)],
        f"distilbert_{n}": [LABELS[i] for i in step08.bert_predict(tok, bert, texts)],
        f"tfidf_lr_{n_main}": [LABELS[i] for i in main_tf.predict(texts)],
        f"tfidf_lr_{n}": [LABELS[i] for i in tf.predict(texts)],
    }
    comp = {}
    for name, p in preds.items():
        base = preds[f"{name.split('_')[0]}_{n_main}" if name.startswith("distilbert") else f"tfidf_lr_{n_main}"]
        comp[name] = step09.bootstrap(gold["gold"], p, ref=None if name.endswith(str(n_main)) else base)
    comp = pd.DataFrame(comp).T.rename(columns={"f1_gap_to_teacher": "f1_gain_vs_main",
                                                "f1_gap_lo": "gain_lo", "f1_gap_hi": "gain_hi"})
    comp.index.name = "model"
    comp.to_csv(config.OUTPUT_DIR / "08b_test_comparison.csv")

    print("\nLearning curve continued (macro-F1 against the teacher, same validation set):")
    print(full.pivot_table(index="n_train", columns="student", values="macro_f1").round(3).to_string())
    print("\nOn my 300 test labels (macro-F1, 95 % interval; gain vs the main student, paired):")
    cols = [c for c in ["accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "f1_gain_vs_main", "gain_lo",
                        "gain_hi"] if c in comp.columns]
    print(comp[cols].to_string())

    write_log(config.OUTPUT_DIR / "08b_more_labels_log.json",
              {**leak_log, "sizes": sizes, "validation_n": len(val), "C_tfidf_lr": C_tfidf, "C_emb_lr": C_emb,
               "curve_added": new_rows, "test_comparison": comp.to_dict("index")})


if __name__ == "__main__":
    main()
