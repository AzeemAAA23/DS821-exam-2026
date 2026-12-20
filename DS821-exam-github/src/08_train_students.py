"""
Step 08: Train the students on the teacher's labels (knowledge distillation).

Input:  data/processed/llm_labels.parquet  (5,000 teacher labels, step 07)
        data/processed/train_exclude_ids.csv (near-copies of dev/test, step 07b)
        data/processed/news_clean.parquet  (normalised titles, for the split)
Output: data/models/                        (the trained students)
        data/processed/student_val_predictions.parquet
        outputs/08_learning_curve.csv and .png
        outputs/08_train_students_log.json

Course link: L3 s. 6 ("always start with Naive Bayes"), L3 s. 35-42 and coding
challenge 3 (fine-tuning DistilBERT), L4 s. 34 and coding challenge 4 (sentence
embeddings), coding challenge 3 (Cohen's kappa), L6 s. 5 (duplicates).

The students (cheapest first)
  nb          Naive Bayes on word counts. The baseline from Lecture 3.
  tfidf_lr    TF-IDF on words and word pairs + logistic regression.
  emb_lr      Sentence embeddings (all-MiniLM-L6-v2, embed() from coding
              challenge 4) + logistic regression.
  distilbert  DistilBERT fine-tuned end to end, with the training loop from
              coding challenge 3 adapted to three labels.

Split
  N_VAL teacher-labelled headlines are held out for validation. The split is by
  normalised title: a headline that occurs twice in the pool (templates repeat
  across years) is always on one side. Otherwise a student is validated on a
  copy of a training headline and its score is too high. Coding challenge 3 uses
  a plain random split; here the data has repeats, so we group.

What "good" means here
  Validation measures agreement with the TEACHER (accuracy, macro-F1, kappa):
  how well the student imitates it. Agreement with MY hand labels is measured
  once, on the untouched test set, in step 09.

Learning curve
  Each student is trained on the first 250, 500, 1,000, 2,500 and 4,500 rows of
  one fixed random order of the training data (nested subsets), and scored on the
  same validation set. A flat end means more teacher labels would not help.

The regularisation C of the logistic regressions is chosen on the validation
set at the full training size and then kept for the whole curve.

Run on Colab with a GPU (DistilBERT and the embeddings). Without a GPU it runs,
but DistilBERT is trained at the full size only (use --bert-curve to force it).
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

torch.manual_seed(config.SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_ID = {lab: i for i, lab in enumerate(config.LABELS)}


# ---- Data ------------------------------------------------------------------

def load_data():
    labels = pd.read_parquet(config.PROCESSED_DIR / "llm_labels.parquet")
    news = pd.read_parquet(config.PROCESSED_DIR / "news_clean.parquet",
                           columns=["news_id", "title_norm", "year"])
    df = labels.merge(news, on="news_id", how="left")
    use_ticker = config.STUDENT_INPUT == "ticker_title"
    df["text"] = [student_text(t, k if use_ticker else None) for t, k in zip(df["title"], df["ticker"])]
    df["y"] = df["llm_label"].map(LABEL_ID)
    # Near-copies of a dev/test headline found by step 07b are left out.
    excl = config.PROCESSED_DIR / "train_exclude_ids.csv"
    if excl.exists():
        drop = set(pd.read_csv(excl)["news_id"])
        print(f"Left out {df['news_id'].isin(drop).sum()} near-copies of dev/test headlines (step 07b).")
        df = df[~df["news_id"].isin(drop)].reset_index(drop=True)
    return df


def split_by_title(df):
    """Train/validation split that keeps repeated titles on one side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=config.N_VAL / len(df), random_state=config.SEED)
    tr, va = next(gss.split(df, groups=df["title_norm"]))
    train, val = df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
    assert not set(train["title_norm"]) & set(val["title_norm"]), "a title is on both sides"
    # One fixed random order, so the learning-curve subsets are nested.
    train = train.sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    return train, val


def agreement(y_true, y_pred):
    """Agreement with the teacher: accuracy, macro-F1, Cohen's kappa (coding challenge 3)."""
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
            "kappa": round(cohen_kappa_score(y_true, y_pred), 3)}


# ---- Students 1-2: bag of words ---------------------------------------------

def make_nb():
    return make_pipeline(CountVectorizer(), MultinomialNB())


def make_tfidf_lr(C):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=2000))


# ---- Student 3: sentence embeddings (embed() from coding challenge 4) --------

class Embedder:
    def __init__(self, name):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    def __call__(self, texts, batch_size=64):
        """Sentence embeddings: mean over the tokens (ignoring padding), length 1."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt").to(device)
            with torch.no_grad():
                h = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            v = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).cpu())
        return torch.cat(out).numpy()


# ---- Student 4: DistilBERT (training loop from coding challenge 3) -----------

def train_bert(texts, labels, seed=None):
    """Fine-tune DistilBERT. Coding challenge 3, adapted to three labels.
    seed: config.SEED unless given (step 08c trains extra seeds)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(config.SEED if seed is None else seed)
    tok = AutoTokenizer.from_pretrained(config.BERT_MODEL)
    bert = AutoModelForSequenceClassification.from_pretrained(
        config.BERT_MODEL, num_labels=len(config.LABELS),
        id2label=dict(enumerate(config.LABELS)), label2id=LABEL_ID).to(device)
    opt = torch.optim.AdamW(bert.parameters(), lr=config.BERT_LR)
    labels = torch.tensor(labels)

    for epoch in range(config.BERT_EPOCHS):
        bert.train()
        perm = torch.randperm(len(labels))
        for i in range(0, len(perm), config.BERT_BATCH):
            b = perm[i:i + config.BERT_BATCH].tolist()
            batch = tok([texts[j] for j in b], padding=True, truncation=True,
                        max_length=config.BERT_MAX_LEN, return_tensors="pt").to(device)
            loss = bert(**batch, labels=labels[b].to(device)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return tok, bert


@torch.no_grad()
def bert_predict(tok, bert, texts):
    bert.eval()
    out = []
    for i in range(0, len(texts), 64):
        batch = tok(texts[i:i + 64], padding=True, truncation=True, max_length=config.BERT_MAX_LEN,
                    return_tensors="pt").to(device)
        out.append(bert(**batch).logits.argmax(1).cpu())
    return torch.cat(out).numpy()


# ---- Main ------------------------------------------------------------------

def pick_C(make, X_train, y_train, X_val, y_val):
    """The C with the highest macro-F1 against the teacher on the validation set."""
    scores = {}
    for C in config.LR_C_GRID:
        m = make(C).fit(X_train, y_train)
        scores[C] = f1_score(y_val, m.predict(X_val), average="macro")
    best = max(scores, key=scores.get)
    print(f"  C grid (macro-F1): {{{', '.join(f'{c}: {s:.3f}' for c, s in scores.items())}}} -> C = {best}")
    return best


def plot_curve(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"nb": "#257de0", "tfidf_lr": "#f47230", "emb_lr": "#00b894", "distilbert": "#f2a600"}
    names = {"nb": "Naive Bayes", "tfidf_lr": "TF-IDF + LR", "emb_lr": "Embeddings + LR",
             "distilbert": "DistilBERT"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for student, g in curve.groupby("student", sort=False):
        g = g.sort_values("n_train")
        ax.plot(g["n_train"], g["macro_f1"], marker="o", markersize=5, linewidth=2,
                color=colours.get(student), label=names.get(student, student))
    sizes = sorted(curve["n_train"].unique())
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:,}" for n in sizes])
    ax.set_xlabel("Teacher labels used for training (log scale)")
    ax.set_ylabel("Macro-F1 against the teacher (validation)")
    ax.set_title("Learning curve: how many teacher labels do the students need?", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "08_learning_curve.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--bert-curve", action="store_true",
                        help="train DistilBERT at every curve size, also without a GPU")
    parser.add_argument("--skip-bert", action="store_true", help="leave DistilBERT out (quick test)")
    args = parser.parse_args()
    bert_curve = args.bert_curve or device == "cuda"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    train, val = split_by_title(df)
    sizes = [n for n in config.CURVE_SIZES if n <= len(train)]
    print(f"Device {device}. {len(train):,} training and {len(val):,} validation headlines "
          f"(split by title, {train['title_norm'].nunique():,} distinct training titles).")
    print(f"Teacher label shares, train: {train['llm_label'].value_counts(normalize=True).round(3).to_dict()}"
          f"  validation: {val['llm_label'].value_counts(normalize=True).round(3).to_dict()}")

    Xtr, ytr, Xva, yva = train["text"].tolist(), train["y"].to_numpy(), val["text"].tolist(), val["y"].to_numpy()
    log = {"n_train": len(train), "n_val": len(val), "student_input": config.STUDENT_INPUT,
           "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}
    curve, final, val_pred, timing = [], {}, {}, {}

    def record(student, n, pred):
        curve.append({"student": student, "n_train": n, **agreement(yva, pred)})

    # 1. Naive Bayes
    print("\nNaive Bayes")
    for n in sizes:
        record("nb", n, make_nb().fit(Xtr[:n], ytr[:n]).predict(Xva))
    t0 = time.time()
    nb = make_nb().fit(Xtr, ytr)
    timing["nb_train_seconds"] = round(time.time() - t0, 2)
    val_pred["nb"] = nb.predict(Xva)
    joblib.dump(nb, config.MODELS_DIR / "nb.joblib")

    # 2. TF-IDF + logistic regression
    print("TF-IDF + logistic regression")
    C_tfidf = pick_C(make_tfidf_lr, Xtr, ytr, Xva, yva)
    for n in sizes:
        record("tfidf_lr", n, make_tfidf_lr(C_tfidf).fit(Xtr[:n], ytr[:n]).predict(Xva))
    t0 = time.time()
    tfidf = make_tfidf_lr(C_tfidf).fit(Xtr, ytr)
    timing["tfidf_lr_train_seconds"] = round(time.time() - t0, 2)
    val_pred["tfidf_lr"] = tfidf.predict(Xva)
    joblib.dump(tfidf, config.MODELS_DIR / "tfidf_lr.joblib")

    # 3. Sentence embeddings + logistic regression
    print("Embeddings + logistic regression")
    embed = Embedder(config.EMBED_MODEL)
    t0 = time.time()
    Etr, Eva = embed(Xtr), embed(Xva)
    timing["embed_seconds_per_1000"] = round((time.time() - t0) / (len(Xtr) + len(Xva)) * 1000, 2)
    make_lr = lambda C: LogisticRegression(C=C, max_iter=2000)  # noqa: E731
    C_emb = pick_C(make_lr, Etr, ytr, Eva, yva)
    for n in sizes:
        record("emb_lr", n, make_lr(C_emb).fit(Etr[:n], ytr[:n]).predict(Eva))
    emb_lr = make_lr(C_emb).fit(Etr, ytr)
    val_pred["emb_lr"] = emb_lr.predict(Eva)
    joblib.dump({"classifier": emb_lr, "embed_model": config.EMBED_MODEL}, config.MODELS_DIR / "emb_lr.joblib")

    # 4. DistilBERT
    if not args.skip_bert:
        print(f"DistilBERT ({'every curve size' if bert_curve else 'full size only'})")
        for n in (sizes[:-1] if bert_curve else []):
            tok, bert = train_bert(Xtr[:n], ytr[:n])
            record("distilbert", n, bert_predict(tok, bert, Xva))
            print(f"  n = {n:,} done")
        t0 = time.time()
        tok, bert = train_bert(Xtr, ytr)
        timing["distilbert_train_seconds"] = round(time.time() - t0, 1)
        val_pred["distilbert"] = bert_predict(tok, bert, Xva)
        record("distilbert", len(Xtr), val_pred["distilbert"])
        bert.save_pretrained(config.MODELS_DIR / "distilbert")
        tok.save_pretrained(config.MODELS_DIR / "distilbert")

    # Results
    for student, pred in val_pred.items():
        final[student] = agreement(yva, pred)
    curve = pd.DataFrame(curve)
    curve.to_csv(config.OUTPUT_DIR / "08_learning_curve.csv", index=False)
    plot_curve(curve)
    out = val[["news_id", "ticker", "title", "llm_label"]].copy()
    for student, pred in val_pred.items():
        out[student] = [config.LABELS[i] for i in pred]
    out.to_parquet(config.PROCESSED_DIR / "student_val_predictions.parquet", index=False)

    print("\nAgreement with the teacher on the validation set (full training size):")
    print(pd.DataFrame(final).T.to_string())
    print("\nLearning curve (macro-F1 against the teacher):")
    print(curve.pivot(index="n_train", columns="student", values="macro_f1").to_string())

    log.update({"teacher_label_shares_train": train["llm_label"].value_counts(normalize=True).round(3).to_dict(),
                "C_tfidf_lr": C_tfidf, "C_emb_lr": C_emb, "bert_curve": bert_curve,
                "bert_settings": {"model": config.BERT_MODEL, "epochs": config.BERT_EPOCHS,
                                  "lr": config.BERT_LR, "batch": config.BERT_BATCH,
                                  "max_length": config.BERT_MAX_LEN},
                "validation_agreement_with_teacher": final, "timing": timing})
    write_log(config.OUTPUT_DIR / "08_train_students_log.json", log)


if __name__ == "__main__":
    main()
