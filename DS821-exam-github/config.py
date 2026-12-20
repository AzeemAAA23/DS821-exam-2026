"""
Project settings in one place: paths, periods, sample sizes and seeds.

Every script imports this file, so a choice (e.g. the number of tickers) is made
here once and documented here once. Change a value here, not inside a script.

Data folder
-----------
By default data lives in ./data inside the repository (ignored by git).
On Google Colab, point it to Google Drive before running a script:

    import os
    os.environ["DS821_DATA_DIR"] = "/content/drive/MyDrive/DS821_exam/data"

Optional: DS821_RAW_DIR puts only the raw downloads somewhere else, e.g. on
Colab's fast local disk ("/content/raw"). Then the 6.3 GB never touch Drive,
but they disappear when the session closes, so run steps 01-04 in one session.
"""

import os
from pathlib import Path

# ---- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DS821_DATA_DIR", ROOT / "data"))
RAW_DIR = Path(os.environ.get("DS821_RAW_DIR", DATA_DIR / "raw"))  # files exactly as downloaded
INTERIM_DIR = DATA_DIR / "interim"      # slimmed / filtered intermediate files
PROCESSED_DIR = DATA_DIR / "processed"  # files the analysis reads
OUTPUT_DIR = ROOT / "outputs"           # small logs, tables and figures (committed)

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Source data (FNSPID, Dong et al. 2024) ---------------------------
HF_REPO_ID = "Zihan1004/FNSPID"
HF_NEWS_FILE = "Stock_news/All_external.csv"      # news 2009 to mid-2020
HF_PRICE_FILE = "Stock_price/full_history.zip"    # daily prices per ticker

NEWS_CSV = RAW_DIR / HF_NEWS_FILE
PRICE_ZIP = RAW_DIR / HF_PRICE_FILE

# Column names in All_external.csv. The first name in each list that exists in
# the file is used. Check them with src/02_inspect_news.py and edit if needed.
NEWS_COLUMNS = {
    "date": ["Date", "date", "datetime"],
    "title": ["Article_title", "title", "Title", "headline"],
    "ticker": ["Stock_symbol", "stock_symbol", "symbol", "ticker"],
    "publisher": ["Publisher", "publisher", "source"],
    "url": ["Url", "url", "URL"],
}

# ---- Sample choices (the reasons are given in the report) ------------------------
START_DATE = "2009-01-01"
END_DATE = "2020-06-30"
TRAIN_END = "2016-12-31"   # LLM labels and model training: up to here
                           # Returns are also evaluated out-of-sample after this
N_TICKERS = 25             # most-covered tickers that also have price data
MANUAL_TICKERS = None      # or a list, e.g. ["AAPL", "MSFT"], to override

# Funds, not firms: a headline about an ETF says nothing about one company's
# prospects. Step 04 skips these and takes the next ticker. Check the chosen
# list by eye (step 04 prints it). Any other fund found that way is added here.
EXCLUDE_TICKERS = ["EWJ", "SLV", "SPY", "QQQ", "GLD", "USO", "EEM", "IWM", "XLF", "DIA", "VXX", "TLT"]

# A ticker's price file must cover this share of its headlines' dates. Catches
# reused tickers, e.g. DOW (Dow Chemical news until 2017, Dow Inc. prices from 2019).
MIN_PRICE_COVERAGE = 0.95

MIN_TITLE_WORDS = 3        # drop headlines shorter than this (often junk)

# Does the headline name the firm it is linked to? FNSPID links each headline to
# a ticker, but "3 tech stocks to buy" may not be about that firm at all.
# Filled in by hand after step 04 (it prints the chosen tickers), as in the
# Lecture 6 coding challenge: ticker -> names and short forms, lower case.
# Step 05 flags each headline (mentions_firm) and logs the share; nothing is dropped.
COMPANY_NAMES = {
    "KR": ["kroger"],
    "GILD": ["gilead"],
    "DISH": ["dish network", "dish"],
    "MDT": ["medtronic"],
    "HD": ["home depot"],
    "MYL": ["mylan"],
    "JWN": ["nordstrom"],
    "FDX": ["fedex"],
    "FCX": ["freeport", "mcmoran", "freeportmcmoran"],   # "Freeport-McMoRan" loses its hyphen
    "WDC": ["western digital"],
    "GRPN": ["groupon"],
    "AVGO": ["broadcom", "avago"],
    "VMW": ["vmware"],
    "CSX": ["csx"],
    "BLK": ["blackrock"],
    "EA": ["electronic arts"],
    "TXN": ["texas instruments"],
    "TJX": ["tjx", "tj maxx", "marshalls"],
    "OXY": ["occidental"],
    "KSS": ["kohls", "kohl"],
    "AXP": ["american express", "amex"],
    "CI": ["cigna"],
    "HAL": ["halliburton"],
    "REGN": ["regeneron"],
    "GME": ["gamestop"],
}

# Use only headlines that name their firm (mentions_firm, step 05) for the hand
# labels and the LLM pool. Step 05 (15 Dec 2026): only 42.4 % of the headlines
# name their firm; the rest are lists and roundups ("Stocks moving in Friday's
# session", "52-week highs") linked to many tickers. They say nothing about one
# firm and would fill the test set with easy "neutral" cases. All headlines stay
# in news_clean.parquet, so later steps can still score them as a robustness check.
SAMPLE_ONLY_FIRM_HEADLINES = True

# Near-duplicates (blocking on ticker + time window, then word Jaccard)
NEAR_DUP_WINDOW_DAYS = 2
NEAR_DUP_JACCARD = 0.8

# Hand labels
N_DEV = 100                # used to tune prompts and thresholds
N_TEST = 300               # untouched until the final evaluation
N_RELABEL = 100            # test headlines I label a second time, blind, for self-agreement
LABELS = ["positive", "neutral", "negative"]

# Leakage check between hand-labelled headlines and the LLM training pool.
# TF-IDF on words and word pairs (cosine). 0.8 catches a copy with a word
# added (~0.93) or swapped. It is deliberately conservative: a long headline
# with one word changed, even "beats" -> "misses" (~0.84), is also removed from
# the training pool. That costs a few training examples, not test validity.
# Short headlines differing in one key word score lower (~0.67) and are kept.
LEAK_COSINE = 0.8

# Market hours (New York) for the before/after-close split
MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16

# Use the time of day in the raw dates? Step 02 (15 Dec 2026): 96.9 % of the
# timestamps are exactly 00:00:00 UTC, i.e. a date without a time. The few with
# a time cluster at 1-8 UTC, which is implausible for US market news in UTC, so
# their time zone is doubtful. With False, every headline is placed on its
# calendar date and treated as possibly after the close: the first return we
# could certainly trade on runs from the next open to its close (step 10, day 1oc).
USE_TIME_OF_DAY = False

# Market benchmark for abnormal returns (AR = r_firm - r_market, Lecture 4).
# Step 04 extracts the first of these that has a price file in the archive.
# If none is there, download the S&P 500 (^GSPC or SPY) later with yfinance.
MARKET_PROXIES = ["SPY", "IVV", "VOO", "QQQ"]

# ---- LLM teacher (step 07) -------------------------------------------------
# A free open-weight model, run on a Colab T4 GPU (Lecture 1, s. 6; Lecture 7, s. 20).
# 7B in 4-bit needs about 5-6 GB of GPU memory. If it does not fit or is too slow,
# use "Qwen/Qwen2.5-3B-Instruct". The report names the model that was used.
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LLM_4BIT = True            # 4-bit quantization (needs a CUDA GPU and bitsandbytes)
LLM_BATCH = 16
N_LLM_LABELS = 5000        # headlines from the LLM pool that the teacher labels

# The instruction the teacher gets. It follows my label guide (Appendix A of the
# report), so the teacher and I use the same definitions. It was tuned on the 100
# dev headlines only and then frozen.
LLM_INSTRUCTION = (
    "You are a financial analyst. Given a news headline and the "
    "ticker of a company, determine whether the headline conveys "
    "positive, negative or neutral financial sentiment towards "
    "that company's stock. Interpret the headline as an investor "
    "would at the time of publication. Use only the information "
    "provided in the headline and focus on the specified ticker. "
    "Do not attempt to predict future stock returns.\n"

    "positive: favourable financial news or bullish signals, "
    "such as earnings beats, upgrades, regulatory approvals, "
    "new contracts, share buybacks, raised guidance or rising "
    "stock prices.\n"

    "negative: unfavourable financial news or bearish signals, "
    "such as earnings misses, downgrades, regulatory rejections, "
    "lawsuits against the company, recalls, lowered guidance "
    "or falling stock prices.\n"

    "neutral: routine information, no clear directional signal, "
    "questions without a view or unresolved conflicting signals.\n"

    "Apply the following rules:\n"

    "1. Price reactions: an explicitly reported rise or fall "
    "in the given ticker's stock takes priority over the inferred "
    "sentiment of the underlying event.\n"

    "2. Earnings: EPS above estimates is positive and EPS below "
    "estimates is negative. When EPS and revenue surprises "
    "conflict, EPS takes priority. If EPS meets expectations "
    "or is unavailable, use revenue versus estimates. Raised "
    "or above-estimate guidance is positive; lowered or "
    "below-estimate guidance is negative. Unresolved conflicts "
    "between earnings and guidance are neutral.\n"

    "3. Analyst ratings: upgrades and price target increases "
    "are positive; downgrades and price target decreases are "
    "negative. Judge the direction of the change, not the "
    "resulting rating. A downgrade to neutral is negative.\n"

    "4. Options activity: likely call buying, such as call "
    "sweeps or calls at the ask, is positive. Likely put "
    "buying is negative. Mixed or ambiguous options activity "
    "is neutral.\n"

    "5. Lists and rankings: classify explicit recommendations "
    "or stock performance according to their direction. "
    "Watchlists and general mentions without a clear direction "
    "are neutral. Do not automatically transfer sector or "
    "market performance to the given ticker.\n"

    "6. Acquisitions: an acquisition announcement is generally "
    "positive for the company being acquired and neutral for "
    "the acquiring company, unless the headline states a clear "
    "favourable or unfavourable consequence for the given ticker.\n"

    "7. Institutional holdings: routine reports of funds buying, "
    "selling or changing stock holdings, including 13F disclosures, "
    "are neutral.\n"

    "Apply the specific rules before general positive or negative "
    "wording. Do not infer unstated facts, motivations or financial "
    "consequences. If no clear directional signal remains, "
    "classify the headline as neutral.\n"

    "Answer with exactly one lowercase word: positive, neutral or negative."
)

# Optional worked examples in the prompt (few-shot): (ticker, headline, label).
# They must never come from the dev or test headlines, or the dev score is no
# longer honest.
# These examples are written by hand to show the rules. Their tickers are not
# among the 25 firms, so they cannot overlap with the dev, test or pool headlines.
LLM_FEW_SHOT = [
    ("ORCL", "Oracle to Acquire NetSuite for $9.3B", "neutral"),
    ("LNKD", "LinkedIn Shares Jump as Microsoft Agrees to Buy Company for $26.2B", "positive"),
    ("XOM", "Stocks Open Higher; Exxon Mobil, Chevron Rise", "positive"),
    ("NKE", "Top Performing Consumer Stocks For March 3 (NKE, LULU, UA)", "positive"),
    ("PG", "Top 10 Consumer Staples Stocks (PG, KO, PEP, CL)", "neutral"),
    ("INTC", "Intel Reports Q2 Adj. EPS $0.72 vs $0.68 Est., Sales $17.0B vs $17.3B Est.", "positive"),
    ("AAPL", "Option Alert: AAPL Jan 150 Calls Sweep: 5000 @ ASK $2.10", "positive"),
    ("MSFT", "Vanguard Group Buys Microsoft Corp, Apple Inc, Sells ...", "neutral"),
]

# ---- Students (step 08) ----------------------------------------------------
# Small, fast models trained on the teacher's labels (knowledge distillation).
N_VAL = 500                          # teacher-labelled headlines kept for validation
CURVE_SIZES = [250, 500, 1000, 2500, 4500]   # learning curve: training labels used
STUDENT_INPUT = "title"              # "title", or "ticker_title" to show the ticker too
LR_C_GRID = [0.5, 1, 2, 5]           # regularisation, chosen on the validation set
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # as in coding challenge 4
BERT_MODEL = "distilbert/distilbert-base-uncased"        # as in coding challenge 3
BERT_EPOCHS = 2                      # coding challenge 3: 2 epochs, lr 3e-5,
BERT_LR = 3e-5                       # batch 16, max_length 64
BERT_BATCH = 16
BERT_MAX_LEN = 64
MODELS_DIR = DATA_DIR / "models"     # trained students (on Drive, not in git)

# ---- Evaluation (step 09) ----------------------------------------------------
FINBERT_MODEL = "ProsusAI/finbert"   # off-the-shelf financial sentiment model
# Zero-shot baseline as in coding challenge 4: the label whose sentence is
# closest to the headline in embedding space. No labels used at all.
ZERO_SHOT_PROMPTS = {
    "positive": "This is good news for the company's stock.",
    "neutral": "This is neutral news with no effect on the company's stock.",
    "negative": "This is bad news for the company's stock.",
}
# Robustness in step 10: headlines that report a price move ("shares rise",
# "Stocks Open Lower; X Surges", "52-week high") describe returns instead of
# predicting them. Rerun step 10 without them (--exclude-price-moves).
PRICE_MOVE_PATTERN = (r"\b(?:higher|lower|surge[sd]?|soar(?:s|ed|ing)?|jump(?:s|ed)?|rall(?:y|ies|ied)|rise[sn]?|"
                      r"rising|rose|fall(?:s|en|ing)?|fell|slide[s]?|slid|drop(?:s|ped)?|plunge[sd]?|spike[sd]?|"
                      r"tumble[sd]?|sink[s]?|sank|climb(?:s|ed)?|gainers?|losers?|movers?|halted|"
                      r"(?:top|best|worst) performing|leading stocks|"
                      r"52-week|premarket|pre-market|after-hours|mid-day|midday|session|trading (?:up|down))\b")
N_BOOT = 1000                        # bootstrap resamples for confidence intervals
# Price of one T4 GPU hour, Colab Enterprise list price (cloud.google.com/colab/pricing,
# checked December 2026). It excludes the machine (CPU, memory) and a 0.07 USD/h
# management fee, so absolute costs are a little low; all GPU models ran on the
# same machine, so the ratios between them are unaffected.
GPU_PRICE_PER_HOUR = 0.42

SEED = 20261214
