"""
Step 06b: Check and freeze my 300 test labels, and make the blind re-label file.

Course link: L1 s. 10 and L7 s. 19 (hand labels as the yardstick), coding
challenge 3 (Cohen's kappa). Self-agreement shows how far one annotator agrees
with himself: no model can be expected to agree with me more than I do.

Input:  data/processed/handlabels_test.xlsx   (my labels, step 06)
Output: data/processed/handlabels_test_frozen.xlsx  (copy that is never edited)
        data/processed/handlabels_relabel.xlsx      (N_RELABEL of the same
            headlines, in a new order, WITHOUT my first labels)
        outputs/06b_freeze_test_labels_log.json     (counts and a fingerprint)

Steps
  1. Every test headline must have one of the three labels.
  2. The file is copied to handlabels_test_frozen.xlsx and its SHA-256
     fingerprint is logged. Step 09 reads the frozen copy and checks the
     fingerprint, so a label changed after this point is noticed.
  3. N_RELABEL headlines are drawn at random and shuffled into a new file with an
     empty label column. Label them again at least a day later, without looking
     at the first labels or at the teacher's test labels.

Run it once. It refuses to overwrite a frozen file with different content, or a
re-label file that already holds labels.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import write_log  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    src = config.PROCESSED_DIR / "handlabels_test.xlsx"
    frozen = config.PROCESSED_DIR / "handlabels_test_frozen.xlsx"
    relabel = config.PROCESSED_DIR / "handlabels_relabel.xlsx"

    # 1. Complete and valid?
    df = pd.read_excel(src)
    lab = df["label"].astype(str).str.strip().str.lower()
    empty = int(df["label"].isna().sum())
    invalid = sorted(set(lab[df["label"].notna()]) - set(config.LABELS))
    print(f"{len(df)} test headlines; label counts: {lab[df['label'].notna()].value_counts().to_dict()}")
    if len(df) != config.N_TEST or empty or invalid:
        sys.exit(f"Not ready: {len(df)} rows (expected {config.N_TEST}), {empty} empty, "
                 f"invalid values {invalid}. Fix the labels and run again.")

    # 2. Freeze
    if frozen.exists() and sha256(frozen) != sha256(src):
        sys.exit("handlabels_test_frozen.xlsx already exists with other content. "
                 "The test labels were changed after freezing: check why before going on.")
    shutil.copy2(src, frozen)
    fingerprint = sha256(frozen)
    print(f"Frozen copy written, SHA-256 {fingerprint[:16]}...")

    # 3. Blind re-label file
    if relabel.exists() and pd.read_excel(relabel)["label"].notna().any():
        sys.exit("handlabels_relabel.xlsx already holds labels; not overwritten.")
    sample = df.sample(config.N_RELABEL, random_state=config.SEED + 1)
    out = sample[["news_id", "ticker", "date_ny", "title"]].copy()
    out["label"] = ""
    out["comment"] = ""
    out.to_excel(relabel, index=False)
    wb = load_workbook(relabel)
    ws = wb.active
    dv = DataValidation(type="list", formula1='"' + ",".join(config.LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(out) + 1}")
    ws.column_dimensions["D"].width = 90
    ws.column_dimensions["F"].width = 40
    ws.freeze_panes = "A2"
    wb.save(relabel)
    print(f"Re-label file written: {relabel.name} ({len(out)} headlines, new order, no labels)")

    write_log(config.OUTPUT_DIR / "06b_freeze_test_labels_log.json",
              {"n_test": len(df), "label_counts": lab.value_counts().to_dict(),
               "frozen_sha256": fingerprint, "n_relabel": len(out),
               "relabel_ids": out["news_id"].tolist()})


if __name__ == "__main__":
    main()
