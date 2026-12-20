"""
Small helpers shared by the scripts: column lookup, light text normalisation,
and a JSON log writer.

Normalisation is only used to find duplicates. The models later see the
original headline: transformers bring their own tokenizer, and case,
punctuation and numbers carry meaning ("Clean lightly", Lecture 2).
"""

import html
import json
import re
import string
import unicodedata
from datetime import datetime
from pathlib import Path

_PUNCT = str.maketrans("", "", string.punctuation + "‘’“”–—")


def resolve_columns(available, candidates):
    """Map our names (date, title, ...) to the column names found in the file.

    `available` is the file's header, `candidates` is config.NEWS_COLUMNS.
    Raises a clear error if a required column is missing.
    """
    found = {}
    for ours, options in candidates.items():
        match = next((c for c in options if c in available), None)
        if match is None and ours in ("date", "title", "ticker"):
            raise KeyError(f"No column for '{ours}'. Tried {options}. "
                           f"The file has: {list(available)}")
        if match is not None:
            found[ours] = match
    return found


def normalize_title(text):
    """Lowercase, NFKC-normalise, strip punctuation and extra whitespace.

    Used to detect duplicates only (see Lecture 2, clean_strings()).
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(_PUNCT)
    return " ".join(text.split())


def word_set(text):
    """Set of words in a normalised title, for Jaccard similarity."""
    return frozenset(text.split())


_DAYS_MONTHS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
_REVISION = re.compile(r"\b(update\s*\d*|revised)\b")


def key_tokens(text):
    """The words that make a templated headline a new story: numbers (dates,
    prices, 'part 2') and weekday or month names. Revision markers such as
    '(Update 1)' and '(revised)' are ignored. Input: a normalised title."""
    words = _REVISION.sub(" ", text).split()
    return frozenset(w for w in words if any(c.isdigit() for c in w) or w in _DAYS_MONTHS)


def keys_compatible(a, b):
    """True unless the key tokens contradict each other. One set may add to the
    other ('q4 earnings preview' vs 'q4 2018 earnings preview'), but different
    numbers or days ('august 8th' vs 'august 9th') mean different stories."""
    return a <= b or b <= a


def jaccard(a, b):
    """Jaccard similarity of two sets (1 = identical, 0 = no overlap)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def write_log(path, record):
    """Write a JSON log with a timestamp, so every number in the report can be
    traced back to a run."""
    record = {"written": datetime.now().isoformat(timespec="seconds"), **record}
    Path(path).write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"Log written to {path}")


def student_text(title, ticker=None):
    """The text a student model reads: the original headline, cleaned lightly.

    Lecture 2, s. 29: for transformers, clean lightly. We only undo HTML escapes
    (&amp; -> &) and normalise whitespace, and keep case, numbers and punctuation.
    With a ticker, it is put in front ("GILD: ..."), as the teacher saw it.
    """
    text = " ".join(html.unescape(str(title)).split())
    return f"{ticker}: {text}" if ticker else text
