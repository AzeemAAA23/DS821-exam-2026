"""
Step 09d: Would a bigger teacher be better? Qwen2.5-14B against Qwen2.5-7B.

Course link: L7 s. 18-20 (model size, cost of running an LLM), L1 ("which
model, and what do you give up?"), coding challenge 3 (kappa).

Why
  When this step was written, step 08b suggested on a single run that more labels
  from the same teacher do not help (step 08c later showed that this rested on one
  lucky run). This step tests the other option directly: does a larger teacher
  agree more with my labels?

Design (decided before the run, 17 Dec 2026, and reported whatever the result)
  - The 14B model gets exactly the frozen prompt, few-shot examples and
    restricted output of the 7B teacher (step 07 with --tag 14b). Nothing is
    tuned for it, and it is run only on the 300 frozen test headlines, so the
    development set is not used to choose a teacher.
  - Scored against my frozen test labels with the same paired bootstrap as
    step 09: gap in macro-F1 to the 7B teacher, 95 % interval.
  - Cost from the measured time per 1,000 headlines and the same GPU price.
  - Only the teachers are compared here; students trained on 14B labels are
    compared in step 08d.

Input:  data/processed/llm_test.parquet (7B), llm_test_14b.parquet (14B),
        handlabels_test_frozen.xlsx (via step 09), outputs/07_llm_test_log.json,
        outputs/07_llm_test_14b_log.json, outputs/07_llm_pool_log.json
Output: outputs/09d_bigger_teacher.csv, outputs/09d_bigger_teacher_log.json

Run after the 14B labels exist (CPU, seconds):  python src/09d_bigger_teacher.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from text_utils import write_log  # noqa: E402

LABELS = config.LABELS
TAG = "14b"


def load_step(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_log(name):
    path = config.OUTPUT_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    step09 = load_step("09_evaluate.py", "step09")
    gold = step09.load_gold()
    t7 = pd.read_parquet(config.PROCESSED_DIR / "llm_test.parquet")[["news_id", "llm_label", "label_mass"]]
    path14 = config.PROCESSED_DIR / f"llm_test_{TAG}.parquet"
    if not path14.exists():
        sys.exit(f"{path14.name} is missing. Run: python src/07_llm_labels.py test "
                 f"--model Qwen/Qwen2.5-14B-Instruct --tag {TAG} --batch 2")
    t14 = pd.read_parquet(path14)[["news_id", "llm_label", "label_mass"]]
    df = (gold.merge(t7.rename(columns={"llm_label": "t7", "label_mass": "mass7"}), on="news_id")
              .merge(t14.rename(columns={"llm_label": "t14", "label_mass": "mass14"}), on="news_id"))
    if len(df) != len(gold):
        sys.exit(f"Only {len(df)} of {len(gold)} test headlines have both teachers' labels.")

    # Same prompt? The fingerprint covers the instruction, the examples and the chat template.
    log7, log14 = read_log("07_llm_test_log.json"), read_log(f"07_llm_test_{TAG}_log.json")
    same_prompt = log7.get("prompt_sha1") == log14.get("prompt_sha1")
    if not same_prompt:
        print(f"WARNING: prompt fingerprints differ ({log7.get('prompt_sha1')} vs {log14.get('prompt_sha1')}). "
              "Check that config.LLM_INSTRUCTION was not changed.")

    rows = {"teacher_7b": step09.bootstrap(df["gold"], df["t7"]),
            "teacher_14b": step09.bootstrap(df["gold"], df["t14"], ref=df["t7"])}
    res = pd.DataFrame(rows).T.rename(columns={"f1_gap_to_teacher": "f1_gap_to_7b"})
    res.index.name = "model"

    # Speed and cost per million headlines, measured on the same kind of GPU
    # Speed on the same 5,000 pool headlines when both teachers labelled them (step 07
    # pool, --tag 14b): more headlines and the same job, so a fairer comparison than
    # the 300 test headlines. Falls back to the test runs otherwise.
    pool7, pool14 = read_log("07_llm_pool_log.json"), read_log(f"07_llm_pool_{TAG}_log.json")
    speed_from = "pool" if (pool7 and pool14) else "test"
    src7, src14 = (pool7, pool14) if speed_from == "pool" else (log7, log14)
    cost = {}
    for name, lg in (("teacher_7b", src7), ("teacher_14b", src14)):
        s = lg.get("seconds_per_1000")
        hours = s * 1000 / 3600 if s else None
        cost[name] = {"seconds_per_1000": s,
                      "gpu_hours_per_million": round(hours, 1) if hours else None,
                      "usd_per_million": round(hours * config.GPU_PRICE_PER_HOUR, 1) if hours else None,
                      "gpu": lg.get("gpu"), "peak_gpu_memory_gb": lg.get("peak_gpu_memory_gb")}
    res = res.join(pd.DataFrame(cost).T)
    res.to_csv(config.OUTPUT_DIR / "09d_bigger_teacher.csv")

    # Where do they differ?
    recall = {m: {c: round(float((df.loc[df["gold"] == c, m] == c).mean()), 3) for c in LABELS}
              for m in ("t7", "t14")}
    shares = {m: df[m].value_counts(normalize=True).reindex(LABELS, fill_value=0).round(3).to_dict()
              for m in ("t7", "t14")}
    agree = {"accuracy": round(float((df["t7"] == df["t14"]).mean()), 3),
             "kappa": round(cohen_kappa_score(df["t7"], df["t14"], labels=LABELS), 3)}
    cross = pd.crosstab(df["t7"], df["t14"]).reindex(index=LABELS, columns=LABELS, fill_value=0)

    show = [c for c in ["accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa", "f1_gap_to_7b",
                        "f1_gap_lo", "f1_gap_hi", "gpu_hours_per_million", "usd_per_million"] if c in res.columns]
    print("On my 300 frozen test labels (95 % intervals; gap = 14B - 7B, paired bootstrap):")
    print(res[show].to_string())
    print(f"\nRecall per class (my label): {recall}")
    print(f"Label shares: {shares}")
    print(f"Agreement between the two teachers: {agree}")
    print(f"\nRows = 7B, columns = 14B:\n{cross.to_string()}")
    print(f"\nSame prompt fingerprint: {same_prompt}; speed measured on the {speed_from} headlines")

    write_log(config.OUTPUT_DIR / "09d_bigger_teacher_log.json",
              {"n_test": len(df), "same_prompt": same_prompt, "speed_from": speed_from, "prompt_sha1_7b": log7.get("prompt_sha1"),
               "prompt_sha1_14b": log14.get("prompt_sha1"), "model_14b": log14.get("model"),
               "results": res.reset_index().to_dict("records"), "recall_per_class": recall,
               "label_shares": shares, "teachers_agree": agree, "cross_7b_14b": cross.to_dict(),
               "median_label_mass": {"7b": round(float(df["mass7"].median()), 3),
                                     "14b": round(float(df["mass14"].median()), 3)}})


if __name__ == "__main__":
    main()
