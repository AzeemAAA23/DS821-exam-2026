"""
Step 09c: A cascade. The cheap student labels every headline, and only the
headlines it is least sure about go to the LLM teacher.

Course link: L7 s. 18-20 (cost of running an LLM), L1 ("score 1 million
headlines per second: which model, and what do you give up?"), coding
challenge 3 (kappa). Related work: LLM cascades, e.g. FrugalGPT (Chen,
Zaharia & Zou 2023).

Why
  Steps 08-09 compare two options for the hedge fund: run the teacher on every
  headline, or run the distilled student. A cascade is a third option: pay for
  the teacher only where the student is uncertain. If the student's uncertainty
  points to its errors, a small share of teacher calls should recover most of
  the gap to the teacher at a fraction of its cost.

How
  Uncertainty = margin = p(most likely label) - p(second most likely), from
  DistilBERT's softmax. For each share f in FRACTIONS (fixed before any cascade
  result was seen), the f least certain headlines take the teacher's label; the rest
  keep the student's. Scored against my frozen test labels with the same paired
  bootstrap as step 09 (gap to the teacher, 95 % interval).
  Cost per million headlines = student hours + f x teacher hours (step 09).

No choice on the test set
  The whole curve is reported. A single recommended share is chosen on the 100
  DEV headlines only, by a rule fixed in advance (RULE below), and then read
  off the test curve. Two caveats: 100 headlines make the choice noisy (one
  headline is about one point), and the prompt was tuned on the same 100, so the
  teacher looks a little better there than elsewhere. That pushes the rule
  towards a larger share, i.e. the cost saving is, if anything, understated.

Added 16 Dec 2026 as an extension, after steps 08-09 had shown that the student
is close to the teacher. It changes no earlier result.

Does the margin find the errors?
  AUC of the margin for telling the student's correct labels from its errors on
  the test set (0.5 = no better than chance). If it is near 0.5, routing by
  margin cannot work, which is a finding in itself.

Input:  data/processed/handlabels_test_frozen.xlsx (via step 09), llm_test.parquet,
        handlabels_dev.xlsx / .csv, llm_dev.parquet, data/models/distilbert,
        outputs/09_speed_cost.csv
Output: outputs/09c_cascade_test.csv, outputs/09c_cascade_dev.csv,
        outputs/09c_cascade.png, outputs/09c_cascade_log.json

Run after step 09:  python src/09c_cascade.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import student_text, write_log  # noqa: E402

LABELS = config.LABELS
FRACTIONS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]   # fixed before any cascade result was seen
# Recommended share: the smallest share whose DEV macro-F1 is within one point of
# the teacher's DEV macro-F1 (the teacher alone is f = 1).
RULE = "smallest share with dev macro-F1 >= teacher dev macro-F1 - 0.01"


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- The cascade (pure function, no files) ---------------------------------

def margins(probs):
    """p(top label) - p(second label) for every row of a probability matrix."""
    p = np.sort(np.asarray(probs), axis=1)
    return p[:, -1] - p[:, -2]


def cascade_labels(student, teacher, margin, fraction):
    """The student's labels, with the `fraction` least certain replaced by the teacher's.
    Ties in the margin are broken by position (stable sort), so the result is fixed."""
    student, teacher = np.asarray(student, dtype=object), np.asarray(teacher, dtype=object)
    k = int(round(fraction * len(student)))
    out = student.copy()
    if k:
        routed = np.argsort(margin, kind="stable")[:k]
        out[routed] = teacher[routed]
    return out


def cascade_curve(gold, student, teacher, margin, bootstrap=None, cost=None):
    """One row per share in FRACTIONS: scores, and with `bootstrap` the paired gap to
    the teacher; with `cost` (student and teacher hours per million) the cost."""
    rows = []
    for f in FRACTIONS:
        lab = cascade_labels(student, teacher, margin, f)
        row = {"share_to_teacher": f, "n_to_teacher": int(round(f * len(lab)))}
        if bootstrap is not None:
            row.update(bootstrap(gold, lab, ref=teacher))
        else:
            row["macro_f1"] = round(f1_score(gold, lab, average="macro", labels=LABELS), 3)
        if cost is not None:
            # the student runs on everything to find the uncertain ones; at f = 1 it is not needed
            hours = cost["teacher_hours"] if f == 1.0 else cost["student_hours"] + f * cost["teacher_hours"]
            row["hours_per_million"] = round(hours, 3)
            row["usd_per_million"] = round(hours * config.GPU_PRICE_PER_HOUR, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def recommended_share(dev_curve):
    """Apply RULE to the dev curve."""
    teacher_f1 = dev_curve.loc[dev_curve["share_to_teacher"] == 1.0, "macro_f1"].iloc[0]
    ok = dev_curve[dev_curve["macro_f1"] >= teacher_f1 - 0.01]
    return float(ok["share_to_teacher"].min())


# ---- DistilBERT probabilities -------------------------------------------------

@torch.no_grad()
def bert_probs(texts, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = config.MODELS_DIR / "distilbert"
    tok = AutoTokenizer.from_pretrained(path)
    bert = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    out = []
    for i in range(0, len(texts), 64):
        batch = tok(texts[i:i + 64], padding=True, truncation=True, max_length=config.BERT_MAX_LEN,
                    return_tensors="pt").to(device)
        out.append(torch.softmax(bert(**batch).logits, dim=1).cpu())
    return torch.cat(out).numpy()          # columns follow LABELS (id2label in step 08)


def plot(curve, speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    x = curve["hours_per_million"]
    ax.fill_between(x, curve["macro_f1_lo"], curve["macro_f1_hi"], color="#257de0", alpha=0.15, linewidth=0)
    ax.plot(x, curve["macro_f1"], "o-", color="#257de0", linewidth=2, markersize=5, label="Cascade")
    for _, r in curve.iterrows():
        ax.annotate(f"{r['share_to_teacher']:.0%}", (r["hours_per_million"], r["macro_f1"]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#4a4a4a")
    ax.scatter([speed["teacher"]], [curve["macro_f1"].iloc[-1]], s=70, color="#f47230", zorder=3,
               label="Teacher alone")
    ax.set_xscale("log")
    ax.set_xlabel("Hours to label one million headlines (log scale)")
    ax.set_ylabel("Macro-F1 against my test labels")
    ax.set_title("Cascade: share of headlines sent to the teacher (95 % bootstrap band)", fontsize=10)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "09c_cascade.png", dpi=200)
    plt.close(fig)


# ---- Main ------------------------------------------------------------------

def main():
    step07 = load_step("07_llm_labels.py", "step07")
    step09 = load_step("09_evaluate.py", "step09")
    device = step09.device

    speed = pd.read_csv(config.OUTPUT_DIR / "09_speed_cost.csv", index_col="model")["hours_per_million"]
    cost = {"student_hours": float(speed["distilbert"]), "teacher_hours": float(speed["teacher"])}

    # Test: my frozen labels, the teacher's labels, the student's probabilities
    gold = step09.load_gold()
    teacher = pd.read_parquet(config.PROCESSED_DIR / "llm_test.parquet")[["news_id", "llm_label"]]
    test = gold.merge(teacher, on="news_id", how="left")
    assert test["llm_label"].notna().all(), "teacher labels missing for some test headlines"
    p = bert_probs([student_text(t) for t in test["title"]], device)
    student = np.array([LABELS[i] for i in p.argmax(1)], dtype=object)
    m = margins(p)

    # Dev: the same, for choosing one recommended share
    dev = step07.read_hand("handlabels_dev")
    dev = dev[dev["label"].isin(LABELS)].merge(
        pd.read_parquet(config.PROCESSED_DIR / "llm_dev.parquet")[["news_id", "llm_label"]], on="news_id")
    p_dev = bert_probs([student_text(t) for t in dev["title"]], device)
    dev_curve = cascade_curve(dev["label"].to_numpy(), np.array([LABELS[i] for i in p_dev.argmax(1)], dtype=object),
                              dev["llm_label"].to_numpy(), margins(p_dev))
    dev_curve.to_csv(config.OUTPUT_DIR / "09c_cascade_dev.csv", index=False)
    share = recommended_share(dev_curve)

    curve = cascade_curve(test["gold"].to_numpy(), student, test["llm_label"].to_numpy(), m,
                          bootstrap=step09.bootstrap, cost=cost)
    # Gap closed: how much of the student-teacher gap each share recovers (0 = none, 1 = all)
    f_student, f_teacher = curve["macro_f1"].iloc[0], curve["macro_f1"].iloc[-1]
    curve["gap_closed"] = ((curve["macro_f1"] - f_student) / (f_teacher - f_student)).round(2) \
        if f_teacher != f_student else np.nan
    curve.to_csv(config.OUTPUT_DIR / "09c_cascade_test.csv", index=False)
    plot(curve, speed)

    # Does the margin point to the student's errors?
    correct = (student == test["gold"].to_numpy()).astype(int)
    auc = roc_auc_score(correct, m) if 0 < correct.sum() < len(correct) else np.nan

    show = curve[["share_to_teacher", "macro_f1", "macro_f1_lo", "macro_f1_hi", "f1_gap_to_teacher",
                  "f1_gap_lo", "f1_gap_hi", "gap_closed", "hours_per_million", "usd_per_million"]]
    print("\nCascade on my 300 test labels (gap to the teacher: paired bootstrap):")
    print(show.to_string(index=False))
    print(f"\nRecommended share, chosen on the dev set ({RULE}): {share:.0%}")
    print(f"AUC of the margin for finding the student's errors: {auc:.3f} (0.5 = chance)")

    write_log(config.OUTPUT_DIR / "09c_cascade_log.json",
              {"fractions": FRACTIONS, "rule": RULE, "recommended_share_from_dev": share,
               "n_dev": len(dev), "n_test": len(test), "margin_auc_for_student_errors": round(float(auc), 3),
               "student_accuracy_test": round(float(correct.mean()), 3),
               "cost_inputs_hours_per_million": cost, "gpu_price_per_hour": config.GPU_PRICE_PER_HOUR,
               "test_curve": curve.to_dict("records"), "dev_curve": dev_curve.to_dict("records")})


if __name__ == "__main__":
    main()
