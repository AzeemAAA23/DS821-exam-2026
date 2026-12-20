"""
Step 07: The LLM teacher labels headlines (positive / neutral / negative).

Course link: L6 s. 28 (an open Qwen model as labeller; validate by hand),
L7 s. 18-20 (same input, same output; structured output; a 7B model on a GPU).

Input:  data/processed/handlabels_dev.xlsx (or .csv), handlabels_test.csv, llm_pool.parquet
Output: data/processed/llm_dev.parquet       (teacher on the 100 dev headlines)
        data/processed/llm_test.parquet      (teacher on the 300 test headlines)
        data/processed/llm_labels.parquet    (teacher on N_LLM_LABELS pool headlines)
        outputs/07_prompt.txt                (the exact prompt, for the appendix)
        outputs/07_llm_<mode>_log.json       (model, GPU, time per 1,000 headlines)

How the teacher answers
  The model reads the instruction (config.LLM_INSTRUCTION), optional worked
  examples (config.LLM_FEW_SHOT) and the headline. We do not let it write free
  text. We read the probability it gives to the first token of each label at
  the start of its answer and pick the largest. This is a restricted output
  space (Lecture 7, s. 18): the same input always gives the same label, there
  is nothing to parse, and we get probabilities (soft labels), which is what
  distillation was first built on (Hinton, Vinyals & Dean 2015). The students
  in step 08 are trained on the most likely label (hard labels); the
  probabilities are used to check the teacher's certainty (step 07b).
  label_mass is the total probability on the three labels. If it is low, the
  model wanted to answer something else: check the prompt.

Run in this order (Colab, T4 GPU):
  python src/07_llm_labels.py dev               # 100 dev headlines + agreement with my labels
      -> config.LLM_INSTRUCTION was revised on these until it was frozen
  python src/07_llm_labels.py pool --limit 200  # time it on 200 headlines first
  python src/07_llm_labels.py pool              # all N_LLM_LABELS; saves every 500, resumes
  python src/07_llm_labels.py test              # 300 test headlines (scored in step 09)
  python src/07_llm_labels.py extra --n 5000    # optional: more labels for step 08b (own file)

Another teacher (step 09d): give it a --tag, so its files never replace the main ones:
  python src/07_llm_labels.py test --model Qwen/Qwen2.5-14B-Instruct --tag 14b --batch 8
  -> data/processed/llm_test_14b.parquet, outputs/07_llm_test_14b_log.json
  Same frozen prompt, same restricted output; nothing is tuned for the new model.
"""

import argparse
import hashlib
import inspect
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from text_utils import write_log

SAVE_EVERY = 500


# ---- the model ------------------------------------------------------------------
def load_model(name):
    """Load tokenizer and model: 4-bit on a CUDA GPU, otherwise full precision."""
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"                      # batch generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if torch.cuda.is_available():
        kwargs = {"device_map": "auto"}
        if config.LLM_4BIT:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16
        device = "cuda"
    else:
        print("No CUDA GPU found: running on CPU. Fine for a test, far too slow for 5,000 "
              "headlines with a 7B model. Use a Colab T4 GPU.")
        kwargs, device = {}, "cpu"
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
    if device == "cpu":
        model = model.to("cpu")
    return tok, model, device


def label_token_ids(tok):
    """For each label, the first token ids of its spellings ('positive', 'Positive', ...)."""
    ids = {}
    for label in config.LABELS:
        variants = {label, label.capitalize(), " " + label, " " + label.capitalize()}
        encoded = [tok.encode(v, add_special_tokens=False) for v in variants]
        ids[label] = {e[0] for e in encoded if e and e[0] != tok.unk_token_id}
    # A first token shared by two labels (e.g. "N" in "Neutral" and "Negative")
    # cannot tell them apart, so it is not used.
    shared = {i for a in ids for b in ids if a != b for i in ids[a] & ids[b]}
    ids = {lab: sorted(v - shared) for lab, v in ids.items()}
    for lab, v in ids.items():
        assert v, f"No token identifies the label '{lab}' on its own: {ids}"
    return ids


# ---- the prompt -------------------------------------------------------------------
def messages(ticker, title):
    """Chat messages for one headline: instruction, worked examples, the headline."""
    msgs = [{"role": "system", "content": config.LLM_INSTRUCTION}]
    for t, h, lab in config.LLM_FEW_SHOT:
        msgs.append({"role": "user", "content": f"Ticker: {t}\nHeadline: {h}"})
        msgs.append({"role": "assistant", "content": lab})
    msgs.append({"role": "user", "content": f"Ticker: {ticker}\nHeadline: {title}"})
    return msgs


def prompt_text(tok, ticker, title):
    return tok.apply_chat_template(messages(ticker, title), tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def classify(tok, model, device, ids, df):
    """Label probabilities for every row of df (columns ticker, title)."""
    prompts = [prompt_text(tok, t, h) for t, h in zip(df["ticker"], df["title"])]
    # Ask the model for the logits of the last position only. Otherwise it builds a
    # batch x prompt length x vocabulary (152k) table, which fills the T4's memory
    # with a long prompt. The result is the same.
    params = inspect.signature(model.forward).parameters
    keep = next(({k: 1} for k in ("logits_to_keep", "num_logits_to_keep") if k in params), {})
    rows = []
    for i in range(0, len(prompts), config.LLM_BATCH):
        batch = tok(prompts[i:i + config.LLM_BATCH], return_tensors="pt", padding=True,
                    add_special_tokens=False).to(device)
        logits = model(**batch, **keep).logits[:, -1, :].float()  # next token after the prompt
        probs = torch.softmax(logits, dim=-1)
        mass = {lab: probs[:, v].sum(dim=1) for lab, v in ids.items()}
        total = sum(mass.values())
        for j in range(probs.shape[0]):
            p = {lab: float(mass[lab][j] / total[j]) for lab in config.LABELS}
            rows.append({**{f"p_{lab}": p[lab] for lab in config.LABELS},
                         "llm_label": max(p, key=p.get), "label_mass": float(total[j])})
    return pd.DataFrame(rows, index=df.index)


# ---- inputs -----------------------------------------------------------------------
def read_hand(stem):
    """Hand-label file: the .xlsx I labelled if it exists, otherwise the .csv."""
    xlsx, csv = config.PROCESSED_DIR / f"{stem}.xlsx", config.PROCESSED_DIR / f"{stem}.csv"
    df = pd.read_excel(xlsx) if xlsx.exists() else pd.read_csv(csv)
    df["label"] = df["label"].astype("string").str.strip().str.lower()
    return df


def agreement_report(df):
    """Teacher vs my dev labels: accuracy, macro-F1, kappa, confusion, disagreements."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
    done = df[df["label"].isin(config.LABELS)]
    if done.empty:
        print("\nNo hand labels in the dev file yet. Label it to see the agreement.")
        return {}
    y, p = done["label"], done["llm_label"]
    out = {"n_labelled": len(done), "accuracy": round(accuracy_score(y, p), 3),
           "macro_f1": round(f1_score(y, p, average="macro", labels=config.LABELS), 3),
           "kappa": round(cohen_kappa_score(y, p), 3)}
    print(f"\nTeacher vs my dev labels: {out}")
    cm = pd.DataFrame(confusion_matrix(y, p, labels=config.LABELS),
                      index=[f"me: {l}" for l in config.LABELS], columns=[f"llm: {l}" for l in config.LABELS])
    print(cm.to_string())
    wrong = done[y != p]
    print(f"\nDisagreements ({len(wrong)}), use them to improve the instruction:")
    for _, r in wrong.iterrows():
        print(f"  me={r['label']:<8} llm={r['llm_label']:<8} [{r['ticker']}] {r['title']}")
    return out


# ---- main ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "test", "pool", "extra"])
    ap.add_argument("--limit", type=int, default=None, help="label only this many (timing test)")
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--n", type=int, default=5000, help="extra mode: how many more pool headlines")
    ap.add_argument("--tag", default=None, help="suffix for the output files of another teacher, e.g. 14b")
    ap.add_argument("--batch", type=int, default=None, help="batch size (default config.LLM_BATCH)")
    args = ap.parse_args()
    if args.model != config.LLM_MODEL and not args.tag:
        sys.exit("Another model needs --tag, so it cannot overwrite the main teacher's files.")
    if args.batch:
        config.LLM_BATCH = args.batch
    sfx = f"_{args.tag}" if args.tag else ""

    if args.mode == "pool":
        pool = pd.read_parquet(config.PROCESSED_DIR / "llm_pool.parquet",
                               columns=["news_id", "ticker", "title", "date_ny", "year"])
        todo = pool.sample(min(config.N_LLM_LABELS, len(pool)), random_state=config.SEED)
        out_path = config.PROCESSED_DIR / f"llm_labels{sfx}.parquet"
    elif args.mode == "extra":
        # More teacher labels for the extended learning curve (step 08b). They come
        # from the same pool, never overlap the main 5,000, and go to their own file,
        # so the main training data and every result built on it stay unchanged.
        pool = pd.read_parquet(config.PROCESSED_DIR / "llm_pool.parquet",
                               columns=["news_id", "ticker", "title", "date_ny", "year"])
        main_ids = pd.read_parquet(config.PROCESSED_DIR / "llm_labels.parquet", columns=["news_id"])["news_id"]
        rest = pool[~pool["news_id"].isin(main_ids)]
        todo = rest.sample(min(args.n, len(rest)), random_state=config.SEED + 2)
        out_path = config.PROCESSED_DIR / f"llm_labels_extra{sfx}.parquet"
    else:
        todo = read_hand(f"handlabels_{args.mode}")
        out_path = config.PROCESSED_DIR / f"llm_{args.mode}{sfx}.parquet"

    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    if len(done) and args.mode in ("pool", "extra"):
        todo = todo[~todo["news_id"].isin(done["news_id"])]      # resume where it stopped
        print(f"Resuming: {len(done):,} already labelled, {len(todo):,} to go")
    elif len(done):
        done = pd.DataFrame()                                      # dev/test: always redo
    if args.limit:
        todo = todo.head(args.limit)

    tok, model, device = load_model(args.model)
    ids = label_token_ids(tok)
    example = prompt_text(tok, "TICKER", "<headline>")
    (config.OUTPUT_DIR / f"07_prompt{sfx}.txt").write_text(example, encoding="utf-8")
    print(f"Model {args.model} on {device}. Label tokens: {ids}")

    t0, parts = time.time(), [done]
    for start in range(0, len(todo), SAVE_EVERY):
        chunk = todo.iloc[start:start + SAVE_EVERY]
        res = chunk[["news_id", "ticker", "title"]].join(classify(tok, model, device, ids, chunk))
        parts.append(res)
        pd.concat(parts, ignore_index=True).to_parquet(out_path, index=False)  # save as we go
        n = start + len(chunk)
        print(f"  {n:,}/{len(todo):,} labelled, {(time.time() - t0) / n * 1000:.0f} s per 1,000")
    seconds = time.time() - t0
    result = pd.concat(parts, ignore_index=True)

    log = {"mode": args.mode, "model": args.model, "tag": args.tag, "batch": config.LLM_BATCH, "device": device,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "four_bit": bool(device == "cuda" and config.LLM_4BIT),
           "prompt_sha1": hashlib.sha1(example.encode()).hexdigest()[:10],
           "n_few_shot": len(config.LLM_FEW_SHOT),
           "n_labelled_this_run": len(todo),
           "seconds_per_1000": round(seconds / max(len(todo), 1) * 1000, 1),
           "label_shares": result["llm_label"].value_counts(normalize=True).round(3).to_dict(),
           "median_label_mass": round(float(result["label_mass"].median()), 3),
           "peak_gpu_memory_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                                  if device == "cuda" else None)}
    if args.mode == "dev":
        merged = todo[["news_id", "label"]].merge(result, on="news_id")
        log["agreement_with_hand_labels"] = agreement_report(merged)
    print(f"\nLabel shares: {log['label_shares']}, median label mass {log['median_label_mass']}")
    write_log(config.OUTPUT_DIR / f"07_llm_{args.mode}{sfx}_log.json", log)


if __name__ == "__main__":
    main()
