"""Stage 0 (historical data) + Stage 1 (query) normalization, spec §10-11.

One function (`normalize_text`) is shared by both the corpus and the
analyst's query text, because lexical retrieval only works if both sides
of the match go through the exact same transform. Deliberately NOT
stemming or stripping stopwords from stored text (spec §10 explicit
instruction) -- only whitespace/unicode/punctuation cleanup, so
`raw_utterance` and `normalized_utterance` stay close enough that showing
either to an analyst is unsurprising.
"""
from __future__ import annotations

import re
import unicodedata

GREETINGS_ONLY = {
    "hi", "hello", "hey", "hii", "heyy", "hiya", "yo", "sup",
    "hello there", "hi there", "good morning", "good afternoon", "good evening",
    "ok", "okay", "k", "kk", "thanks", "thank you", "thx", "ty",
    "test", "testing", "...", "?", "??", "???",
}

_WS_RE = re.compile(r"\s+")
_REPEAT_PUNCT_RE = re.compile(r"([!?.,])\1{1,}")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")  # "sooooo" -> "soo"
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_ENTITY_RE = re.compile(r"&(amp|lt|gt|quot|#39|apos);")
_HTML_ENTITY_MAP = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "#39": "'", "apos": "'"}


def normalize_text(text: str) -> str:
    """Unicode-normalize, lowercase, collapse whitespace, collapse repeated
    punctuation/characters, strip URLs and HTML entities. Does NOT stem or
    remove stopwords -- that would destroy the exact-phrase signal lexical
    retrieval depends on (spec §10)."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _HTML_ENTITY_RE.sub(lambda m: _HTML_ENTITY_MAP[m.group(1)], t)
    t = _URL_RE.sub(" ", t)
    t = t.lower()
    t = _REPEAT_PUNCT_RE.sub(r"\1", t)
    t = _REPEAT_CHAR_RE.sub(r"\1\1\1", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def token_count(normalized_text: str) -> int:
    return len(normalized_text.split())


def is_low_signal(normalized_text: str) -> bool:
    """Drop only genuinely contentless rows: empty, no alphanumeric
    characters at all, or an exact match to a closed greeting/ack set.
    Deliberately does NOT drop by token count -- short real utterances
    ("APR?", "fees", "close account") are exactly what spec §43 requires
    the system to keep handling."""
    if not normalized_text:
        return True
    if not re.search(r"[a-z0-9]", normalized_text):
        return True
    stripped = normalized_text.strip(" ?!.")
    return stripped in GREETINGS_ONLY


def prepare_corpus_frame(df):
    """Adds normalized_text/token_count/is_low_signal columns and drops
    low-signal rows. Kept as a plain function (not a class) so it's
    trivially unit-testable on a small DataFrame."""
    df = df.copy()
    df["normalized_text"] = df["utterance_text"].map(normalize_text)
    df["token_count"] = df["normalized_text"].map(token_count)
    df["is_low_signal"] = df["normalized_text"].map(is_low_signal)
    before = len(df)
    df = df[~df["is_low_signal"]].reset_index(drop=True)
    dropped = before - len(df)
    return df, dropped
