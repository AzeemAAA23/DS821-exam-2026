"""
Step 09: Score every model against my frozen test labels, and measure speed and cost.

Course link: L1 s. 10 and L7 s. 19 (hand labels as the yardstick; check with
something other than the model itself), coding challenge 1 (a transformers
pipeline with batching, used for FinBERT), coding challenge 3 (Cohen's kappa),
coding challenge 4 (zero-shot with label sentences), L4 s. 27 (the era of a text).

Input:  data/processed/handlabels_test_frozen.xlsx  (my 300 labels, frozen in 06b)
        data/processed/handlabels_relabel.xlsx      (100 of them labelled again)
        data/processed/llm_test.parquet             (teacher, step 07)
        data/models/                                (students, step 08)
Output: outputs/09_test_results.csv        (every model: accuracy, macro-F1, kappa, 95 % CI)
        outputs/09_by_period.csv           (2009-2016 vs 2017-2020)
        outputs/09_confusion.csv           (confusion counts per model)
        outputs/09_speed_cost.csv          (seconds and cost per million headlines)
        outputs/09_self_disagreements.csv  (where I disagreed with myself)
        outputs/09_vs_finbert.csv          (paired macro-F1 gap of each model to FinBERT)
        outputs/09_majority_baseline.csv   (always the most common label: the chance level)
        outputs/09_test_scores.png, outputs/09_cost_quality.png
        data/processed/test_predictions.parquet
        outputs/09_evaluate_log.json

The models
  teacher     Qwen2.5-7B-Instruct with my frozen prompt (step 07)
  nb, tfidf_lr, emb_lr, distilbert   the students (step 08)
  finbert     ProsusAI/finbert as it comes: the off-the-shelf alternative
  zero_shot   sentence embeddings and three label sentences, no labels at all

Two yardsticks
  1. My labels (the gold standard): how good is each model?
  2. The teacher's labels: how well does each student imitate the teacher?
     A student can only be as good as the teacher if it imitates it well.

Uncertainty
  300 headlines give wide intervals. Every score has a 95 % bootstrap interval
  (N_BOOT resamples of the 300 headlines). The gap between each model and the
  teacher is bootstrapped on the same resamples (paired), which is tighter.

Self-agreement
  100 test headlines were labelled a second time, a day later and blind. My
  agreement with myself is the ceiling for every model. The step stops if the
  re-label file is not filled in, so the teacher's test labels are never shown
  before the re-labelling is done (use --no-relabel to run without it).

Speed and cost
  Seconds per 1,000 headlines are measured on this machine (1,000 test titles,
  after a warm-up). The teacher's speed comes from its pool run (5,000 headlines).
  GPU models are costed at GPU_PRICE_PER_HOUR; models that run on a CPU are
  marked as CPU, where the cost per million headlines is close to zero.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

# Reuse the student code from step 08 (Embedder, bert_predict), so both steps
# read the headlines in exactly the same way.
_spec = importlib.util.spec_from_file_location("step08", Path(__file__).with_name("08_train_students.py"))
step08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step08)

device = step08.device
LABELS = config.LABELS
NAMES = {"teacher": "Teacher: Qwen2.5-7B", "nb": "Naive Bayes", "tfidf_lr": "TF-IDF + LR",
         "emb_lr": "Embeddings + LR", "distilbert": "DistilBERT", "finbert": "FinBERT (off the shelf)",
         "zero_shot": "Zero-shot embeddings"}
MODEL_COLOUR, TEACHER_COLOUR = "#257de0", "#f47230"
RUNS_ON = {"teacher": "GPU", "nb": "CPU", "tfidf_lr": "CPU", "emb_lr": "GPU", "distilbert": "GPU",
           "finbert": "GPU", "zero_shot": "GPU"}


# ---- Data ------------------------------------------------------------------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_label(x):
    return x.astype(str).str.strip().str.lower()


def load_gold():
    frozen = config.PROCESSED_DIR / "handlabels_test_frozen.xlsx"
    log = json.loads((config.OUTPUT_DIR / "06b_freeze_test_labels_log.json").read_text())
    if sha256(frozen) != log["frozen_sha256"]:
        sys.exit("The frozen test labels differ from the fingerprint logged in step 06b. Stop and check.")
    gold = pd.read_excel(frozen)
    gold["gold"] = norm_label(gold["label"])
    gold["date_ny"] = pd.to_datetime(gold["date_ny"])
    gold["period"] = np.where(gold["date_ny"] <= pd.Timestamp(config.TRAIN_END),
                              f"{config.START_DATE[:4]}-{config.TRAIN_END[:4]}",
                              f"{int(config.TRAIN_END[:4]) + 1}-{config.END_DATE[:4]}")
    return gold[["news_id", "ticker", "date_ny", "period", "title", "gold"]]


def load_relabel(gold):
    path = config.PROCESSED_DIR / "handlabels_relabel.xlsx"
    if not path.exists():
        return None
    re_ = pd.read_excel(path)
    if re_["label"].isna().any():
        return None
    re_["second"] = norm_label(re_["label"])
    return re_[["news_id", "second"]].merge(gold[["news_id", "title", "gold"]], on="news_id")


# ---- Metrics ---------------------------------------------------------------

def scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=LABELS),
            "kappa": cohen_kappa_score(y, p, labels=LABELS)}


def bootstrap(y, p, ref=None, n=config.N_BOOT, seed=config.SEED):
    """Point estimates with 95 % intervals; with ref, also the paired gap to ref."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    point = scores(y, p)
    draws = {k: [] for k in point}
    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        for k, v in scores(y[i], p[i]).items():
            draws[k].append(v)
        if ref is not None:
            r = np.asarray(ref)
            gaps.append(f1_score(y[i], p[i], average="macro", labels=LABELS)
                        - f1_score(y[i], r[i], average="macro", labels=LABELS))
    out = {}
    for k, v in point.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k], out[f"{k}_lo"], out[f"{k}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
    if ref is not None:
        lo, hi = np.percentile(gaps, [2.5, 97.5])
        out["f1_gap_to_teacher"] = round(point["macro_f1"] - scores(y, ref)["macro_f1"], 3)
        out["f1_gap_lo"], out["f1_gap_hi"] = round(lo, 3), round(hi, 3)
    return out


# ---- The models ------------------------------------------------------------

def load_predictors():
    """Each predictor maps a list of texts to a list of labels."""
    preds = {}
    nb = joblib.load(config.MODELS_DIR / "nb.joblib")
    preds["nb"] = lambda t: [LABELS[i] for i in nb.predict(t)]
    tfidf = joblib.load(config.MODELS_DIR / "tfidf_lr.joblib")
    preds["tfidf_lr"] = lambda t: [LABELS[i] for i in tfidf.predict(t)]

    emb = joblib.load(config.MODELS_DIR / "emb_lr.joblib")
    embed = step08.Embedder(emb["embed_model"])
    preds["emb_lr"] = lambda t: [LABELS[i] for i in emb["classifier"].predict(embed(t))]

    v_labels = embed([config.ZERO_SHOT_PROMPTS[lab] for lab in LABELS])  # coding challenge 4
    preds["zero_shot"] = lambda t: [LABELS[i] for i in (embed(t) @ v_labels.T).argmax(1)]

    bert_dir = config.MODELS_DIR / "distilbert"
    if bert_dir.exists():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(bert_dir)
        bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
        preds["distilbert"] = lambda t: [LABELS[i] for i in step08.bert_predict(tok, bert, t)]

    from transformers import pipeline  # coding challenge 1
    finbert = pipeline("text-classification", model=config.FINBERT_MODEL,
                       device=0 if device == "cuda" else -1)
    preds["finbert"] = lambda t: [r["label"].lower() for r in finbert(t, batch_size=32, truncation=True)]
    return preds


def seconds_per_1000(fn, texts):
    fn(texts[:32])                                    # warm-up (loading, GPU start)
    batch = (texts * (1000 // len(texts) + 1))[:1000]
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    fn(batch)
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


# ---- Figures ---------------------------------------------------------------

def plot_scores(res, self_f1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(r))
    for yi, (m, row) in zip(y, r.iterrows()):
        c = TEACHER_COLOUR if m == "teacher" else MODEL_COLOUR
        ax.errorbar(row["macro_f1"], yi, xerr=[[row["macro_f1"] - row["macro_f1_lo"]],
                                               [row["macro_f1_hi"] - row["macro_f1"]]],
                    fmt="o", color=c, ecolor=c, elinewidth=2, capsize=0, markersize=6)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[m] for m in r.index], fontsize=9)
    if self_f1 is not None:
        ax.axvline(self_f1, color="#7a7a7a", linestyle="--", linewidth=1.5)
        ax.text(self_f1, 1.01, "my self-agreement", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color="#4a4a4a")
    ax.set_xlabel("Macro-F1 against my test labels (95 % bootstrap interval, 300 headlines)")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "09_test_scores.png", dpi=200)
    plt.close(fig)


def plot_cost_quality(res, speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = res.join(speed)
    fig, ax = plt.subplots(figsize=(7, 4))
    colours = [TEACHER_COLOUR if m == "teacher" else MODEL_COLOUR for m in d.index]
    ax.scatter(d["hours_per_million"], d["macro_f1"], s=60, color=colours, edgecolor="white", linewidth=1.5,
               zorder=3)
    # Push labels of points that sit close together apart (in axis-relative units).
    lx = np.log10(d["hours_per_million"].clip(lower=1e-6))
    xn = (lx - lx.min()) / max(lx.max() - lx.min(), 1e-9)
    yn = (d["macro_f1"] - d["macro_f1"].min()) / max(d["macro_f1"].max() - d["macro_f1"].min(), 1e-9)
    offset = pd.Series(0.0, index=d.index)
    order = list(yn.sort_values().index)
    for a, b in zip(order, order[1:]):
        if abs(xn[a] - xn[b]) < 0.3 and abs(yn[a] - yn[b]) < 0.06:
            offset[a], offset[b] = offset[a] - 5, offset[b] + 5
    for m, row in d.iterrows():
        ax.annotate(NAMES[m], (row["hours_per_million"], row["macro_f1"]), xytext=(7, offset[m]),
                    textcoords="offset points", va="center", fontsize=8, color="#191919")
    ax.set_xscale("log")
    ax.set_xlabel("Hours to label one million headlines (log scale)")
    ax.set_ylabel("Macro-F1 against my test labels")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "09_cost_quality.png", dpi=200)
    plt.close(fig)


# ---- Main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 09: evaluate all models on the test set")
    parser.add_argument("--no-relabel", action="store_true",
                        help="run although the 100 re-labels are not done (no self-agreement)")
    args = parser.parse_args()

    gold = load_gold()
    relabel = load_relabel(gold)
    if relabel is None and not args.no_relabel:
        sys.exit("handlabels_relabel.xlsx is missing or not filled in. Re-label the 100 headlines first, "
                 "so the teacher's test labels are not seen before (or run with --no-relabel).")

    teacher = pd.read_parquet(config.PROCESSED_DIR / "llm_test.parquet")[["news_id", "llm_label"]]
    df = gold.merge(teacher.rename(columns={"llm_label": "teacher"}), on="news_id", how="left")
    assert df["teacher"].notna().all(), "teacher labels missing for some test headlines"
    texts = [student_text(t) for t in df["title"]]

    print(f"{len(df)} test headlines, device {device}. My labels: "
          f"{df['gold'].value_counts().to_dict()}")
    predictors = load_predictors()
    speed = {}
    for m, fn in predictors.items():
        df[m] = fn(texts)
        speed[m] = seconds_per_1000(fn, texts)
        print(f"  {NAMES[m]:24s} done, {speed[m]:.2f} s per 1,000")
    pool_log = json.loads((config.OUTPUT_DIR / "07_llm_pool_log.json").read_text())
    speed["teacher"] = pool_log["seconds_per_1000"]
    models = ["teacher"] + list(predictors)

    # 1. Against my labels, and the students against the teacher
    rows = {}
    for m in models:
        rows[m] = bootstrap(df["gold"], df[m], ref=None if m == "teacher" else df["teacher"])
        if m != "teacher":
            rows[m]["agree_with_teacher"] = round(accuracy_score(df["teacher"], df[m]), 3)
            rows[m]["kappa_with_teacher"] = round(cohen_kappa_score(df["teacher"], df[m], labels=LABELS), 3)
    res = pd.DataFrame(rows).T
    res.index.name = "model"
    res.to_csv(config.OUTPUT_DIR / "09_test_results.csv")

    # Paired comparisons with FinBERT (is a student better than the off-the-shelf
    # model?), and a majority-class baseline that shows what "chance" scores look like
    vs_finbert = {m: bootstrap(df["gold"], df[m], ref=df["finbert"])
                  for m in ["distilbert", "emb_lr", "tfidf_lr", "nb", "teacher"]}
    (pd.DataFrame(vs_finbert).T
     .rename(columns={"f1_gap_to_teacher": "f1_gap_to_finbert", "f1_gap_lo": "gap_lo", "f1_gap_hi": "gap_hi"})
     .to_csv(config.OUTPUT_DIR / "09_vs_finbert.csv"))
    majority = df["gold"].value_counts().idxmax()
    pd.Series(bootstrap(df["gold"], [majority] * len(df))).to_csv(config.OUTPUT_DIR / "09_majority_baseline.csv")
    print(f"Majority class: {majority}")

    # 2. By period
    per = []
    for period, g in df.groupby("period"):
        for m in models:
            s = bootstrap(g["gold"], g[m], n=config.N_BOOT // 2)
            per.append({"period": period, "model": m, "n": len(g), **s})
    per = pd.DataFrame(per)
    per.to_csv(config.OUTPUT_DIR / "09_by_period.csv", index=False)

    # 3. Confusion counts
    conf = []
    for m in models:
        cm = confusion_matrix(df["gold"], df[m], labels=LABELS)
        for i, g_lab in enumerate(LABELS):
            for j, p_lab in enumerate(LABELS):
                conf.append({"model": m, "gold": g_lab, "predicted": p_lab, "n": int(cm[i, j])})
    pd.DataFrame(conf).to_csv(config.OUTPUT_DIR / "09_confusion.csv", index=False)

    # 4. Speed and cost per million headlines
    sp = pd.DataFrame({"seconds_per_1000": pd.Series(speed)})
    sp["runs_on"] = [RUNS_ON[m] for m in sp.index]
    sp["hours_per_million"] = sp["seconds_per_1000"] * 1000 / 3600
    sp["usd_per_million"] = np.where(sp["runs_on"] == "GPU", sp["hours_per_million"] * config.GPU_PRICE_PER_HOUR,
                                     np.nan)
    sp["times_faster_than_teacher"] = speed["teacher"] / sp["seconds_per_1000"]
    sp = sp.round(4)
    sp.index.name = "model"
    sp.to_csv(config.OUTPUT_DIR / "09_speed_cost.csv")

    # 5. Self-agreement
    self_scores, self_f1 = None, None
    if relabel is not None:
        self_scores = bootstrap(relabel["gold"], relabel["second"])
        self_f1 = self_scores["macro_f1"]
        dis = relabel[relabel["gold"] != relabel["second"]]
        dis[["title", "gold", "second"]].rename(columns={"gold": "first_label", "second": "second_label"}).to_csv(
            config.OUTPUT_DIR / "09_self_disagreements.csv", index=False)
        on_100 = df[df["news_id"].isin(relabel["news_id"])]
        self_scores["teacher_on_same_100_accuracy"] = round(accuracy_score(on_100["gold"], on_100["teacher"]), 3)
        self_scores["n_disagreements"] = len(dis)

    df.to_parquet(config.PROCESSED_DIR / "test_predictions.parquet", index=False)
    plot_scores(res, self_f1)
    plot_cost_quality(res, sp)

    show = res[["accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa"]].copy()
    show.index = [NAMES[m] for m in show.index]
    print("\nAgainst my 300 test labels (95 % bootstrap interval for macro-F1):")
    print(show.to_string())
    gap = res.loc[[m for m in models if m != "teacher"],
                  ["f1_gap_to_teacher", "f1_gap_lo", "f1_gap_hi", "agree_with_teacher", "kappa_with_teacher"]]
    gap.index = [NAMES[m] for m in gap.index]
    print("\nGap to the teacher (macro-F1, paired bootstrap) and agreement with the teacher's labels:")
    print(gap.to_string())
    print("\nBy period (macro-F1):")
    print(per.pivot(index="model", columns="period", values="macro_f1").rename(index=NAMES).to_string())
    print("\nSpeed and cost per million headlines:")
    print(sp.rename(index=NAMES).to_string())
    if self_scores:
        print(f"\nMy self-agreement on {len(relabel)} re-labelled headlines: accuracy {self_scores['accuracy']:.3f}, "
              f"macro-F1 {self_scores['macro_f1']:.3f}, kappa {self_scores['kappa']:.3f} "
              f"[{self_scores['kappa_lo']:.2f}, {self_scores['kappa_hi']:.2f}]; "
              f"{self_scores['n_disagreements']} disagreements "
              f"(outputs/09_self_disagreements.csv)")

    write_log(config.OUTPUT_DIR / "09_evaluate_log.json",
              {"n_test": len(df), "device": device, "gold_shares": df["gold"].value_counts(normalize=True).round(3)
               .to_dict(), "results": res.to_dict("index"), "speed_cost": sp.to_dict("index"),
               "self_agreement": self_scores, "n_boot": config.N_BOOT,
               "gpu_price_per_hour": config.GPU_PRICE_PER_HOUR})


if __name__ == "__main__":
    main()
