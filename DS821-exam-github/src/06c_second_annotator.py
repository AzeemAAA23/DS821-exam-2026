"""
Step 06c: A second annotator. How far does another person agree with me?

Course link: L1 s. 10 and L7 s. 19 (hand labels as the yardstick), coding
challenge 3 (Cohen's kappa).

Why
  All gold labels are mine, and my agreement with myself (kappa 0.95, step 09)
  was measured one day after the first labelling, so memory may inflate it.
  A second person who labels by my label guide gives an independent check:
    - of my definition: can someone else apply it from the guide alone?
    - of the ceiling: if two people agree less than I agree with myself, the
      room left for a better teacher is smaller than kappa 0.95 suggests.

Design (decided before the labelling, 17 Dec 2026, and reported whatever the result)
  - 50 headlines drawn at random from the 100 I re-labelled (step 06b), so my
    self-agreement and the agreement between us are measured on the SAME
    headlines. Drawn with a fixed seed, shown in a new order, without labels.
  - The second annotator gets only the label guide (Appendix A) and the file. They do
    not see my labels, the teacher's labels or any model output.
  - Agreement with bootstrap 95 % intervals. With 50 headlines the intervals
    are wide (kappa about +-0.15): this is a check, not a precise measurement.

Run
  python src/06c_second_annotator.py make    # writes handlabels_second.xlsx
  (the second annotator fills in the label column, by the label guide)
  python src/06c_second_annotator.py score   # after step 09 (needs its predictions)

Input:  handlabels_test_frozen.xlsx, handlabels_relabel.xlsx, (score)
        handlabels_second.xlsx, test_predictions.parquet (step 09)
Output: data/processed/handlabels_second.xlsx, outputs/06c_second_annotator.csv,
        outputs/06c_second_annotator_log.json
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import write_log  # noqa: E402

LABELS = config.LABELS
N_SECOND = 50
SECOND = config.PROCESSED_DIR / "handlabels_second.xlsx"


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def norm(s):
    return s.astype("string").str.strip().str.lower()


def make():
    if SECOND.exists() and pd.read_excel(SECOND)["label"].notna().any():
        sys.exit(f"{SECOND.name} already holds labels; not overwritten.")
    relabel = pd.read_excel(config.PROCESSED_DIR / "handlabels_relabel.xlsx")
    sample = relabel.sample(N_SECOND, random_state=config.SEED + 3)
    out = sample[["news_id", "ticker", "date_ny", "title"]].copy()
    out["label"] = ""
    out["comment"] = ""
    out.to_excel(SECOND, index=False)
    wb = load_workbook(SECOND)
    ws = wb.active
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(out) + 1}")
    ws.column_dimensions["D"].width = 90
    ws.column_dimensions["F"].width = 40
    ws.freeze_panes = "A2"
    wb.save(SECOND)
    print(f"Written: {SECOND.name} ({len(out)} headlines, no labels). Give it to the second annotator "
          f"together with the label guide, and nothing else.")


def score():
    step09 = load_step("09_evaluate.py", "step09")
    gold = step09.load_gold()[["news_id", "gold"]]
    second = pd.read_excel(SECOND)
    second["second_annotator"] = norm(second["label"])
    bad = second[~second["second_annotator"].isin(LABELS)]
    if len(bad):
        sys.exit(f"{len(bad)} rows in {SECOND.name} have no valid label. Fill them in first.")
    mine2 = pd.read_excel(config.PROCESSED_DIR / "handlabels_relabel.xlsx")
    mine2["me_again"] = norm(mine2["label"])
    preds = pd.read_parquet(config.PROCESSED_DIR / "test_predictions.parquet")
    models = [m for m in ("teacher", "distilbert", "finbert") if m in preds.columns]
    df = (second[["news_id", "second_annotator"]]
          .merge(gold, on="news_id").merge(mine2[["news_id", "me_again"]], on="news_id")
          .merge(preds[["news_id"] + models], on="news_id"))
    if len(df) != N_SECOND:
        sys.exit(f"Only {len(df)} of {N_SECOND} headlines could be matched.")

    # Pairs scored on the same 50 headlines. bootstrap(y, p): y is the reference.
    pairs = [("me (first)", "me again", "gold", "me_again"),
             ("me (first)", "second annotator", "gold", "second_annotator"),
             ("me again", "second annotator", "me_again", "second_annotator")]
    pairs += [("me (first)", m, "gold", m) for m in models]
    pairs += [("second annotator", m, "second_annotator", m) for m in models]
    rows = []
    for a, b, ca, cb in pairs:
        r = step09.bootstrap(df[ca], df[cb])
        rows.append({"reference": a, "compared": b, **r})
    res = pd.DataFrame(rows)
    res.to_csv(config.OUTPUT_DIR / "06c_second_annotator.csv", index=False)

    cross = pd.crosstab(df["gold"], df["second_annotator"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    dis = df[df["gold"] != df["second_annotator"]]
    show = [c for c in ["reference", "compared", "accuracy", "macro_f1", "kappa", "kappa_lo", "kappa_hi"]
            if c in res.columns]
    print(f"Agreement on the same {len(df)} headlines (95 % bootstrap intervals):")
    print(res[show].to_string(index=False))
    print(f"\nRows = me, columns = second annotator:\n{cross.to_string()}")
    print(f"\nDisagreements with my first labels ({len(dis)}):")
    titles = second.set_index("news_id")["title"]
    for _, r in dis.iterrows():
        print(f"  me={r['gold']:<8} second={r['second_annotator']:<8} {titles[r['news_id']]}")

    write_log(config.OUTPUT_DIR / "06c_second_annotator_log.json",
              {"n": len(df), "results": res.to_dict("records"), "cross_me_second": cross.to_dict(),
               "n_disagreements_with_me": len(dis)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "score"])
    args = ap.parse_args()
    make() if args.mode == "make" else score()


if __name__ == "__main__":
    main()
