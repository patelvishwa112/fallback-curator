"""Analyst input -> Query Profile -> query variants (spec §8, §11, §20).

Query expansion is deliberately conservative (spec §11: "increase recall
without creating a huge number of unrelated search terms"). We do NOT run
a general synonym expander or an LLM paraphraser here -- the analyst's own
synthetic_examples/positive_examples ARE the query variants the spec's §11
example shows ("close savings account", "cancel savings account",
"terminate savings account"), so the only invented expansion is a tiny
whole-word suffix stripper on explicit keywords, used purely to build a
recall-boosting regex (never shown to anyone, never used to relabel
stored text).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from fallback_curator.config import QueryProfile
from fallback_curator.pipeline.normalize import normalize_text

_SUFFIXES = ["ing", "edly", "ed", "es", "s"]


def stem(word: str) -> str:
    """Whole-word suffix stripping, longest match first. Not a real
    stemmer (no Porter/Snowball dependency) -- just enough to link
    close/closing/closed/closes for regex-based recall (spec §11, §45).

    Also strips a trailing "e" after the main suffix pass: without it,
    stem("close")="close" but stem("closing")="clos" -- two DIFFERENT
    stems for the same root word, so which morphological form the analyst
    happened to type would silently change what matched. "close"/"closed"/
    "closing"/"closes" all now stem to "clos" regardless of input form.
    """
    w = word.lower()
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) - 1 >= 3:
        w = w[:-1]
    return w


def stem_regex(word: str) -> re.Pattern:
    s = re.escape(stem(word))
    return re.compile(rf"\b{s}\w*\b")


@dataclass
class QueryVariants:
    profile: QueryProfile
    normalized_query_texts: list[str] = field(default_factory=list)  # topic/intent/description/synthetic/positive
    normalized_negative_texts: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)          # normalized, deduped
    keyword_stem_patterns: dict = field(default_factory=dict)  # keyword -> compiled regex
    phrases: list[str] = field(default_factory=list)           # multi-word exact phrases
    exclusion_keywords: list[str] = field(default_factory=list)
    regex_patterns: list[re.Pattern] = field(default_factory=list)


def build_query_variants(profile: QueryProfile) -> QueryVariants:
    seen = set()
    norm_texts = []
    for t in profile.all_query_texts():
        n = normalize_text(t)
        if n and n not in seen:
            seen.add(n)
            norm_texts.append(n)

    neg_seen = set()
    norm_neg = []
    for t in profile.negative_examples:
        n = normalize_text(t)
        if n and n not in neg_seen:
            neg_seen.add(n)
            norm_neg.append(n)

    # Keywords: explicit analyst keywords + entities, normalized + deduped.
    # Deliberately NOT auto-extracted from free text (that's what the cheap
    # lexical stage's TF-IDF/BM25 paths are for) -- keywords here are meant
    # to be high-precision, analyst-authored signal (spec §45).
    kw_seen = set()
    keywords = []
    for k in list(profile.keywords) + list(profile.entities):
        nk = normalize_text(k)
        if nk and nk not in kw_seen:
            kw_seen.add(nk)
            keywords.append(nk)

    # Multi-word keywords ("green card", "stock market") must NOT get a
    # stem pattern built from `k.split()[-1]` alone -- that silently
    # discards every word but the last, so "green card" became a bare
    # "card"-stem regex matching "SIM card", and "stock market" would have
    # matched any "job market"/"housing market". Multi-word keywords are
    # phrase-matched instead (exact phrase, spec §12.6); only single-word
    # keywords get the suffix-stripped stem-regex treatment (spec §12.1).
    # See docs/JOURNEY.md.
    single_word_keywords = [k for k in keywords if k and " " not in k]
    stem_patterns = {k: stem_regex(k) for k in single_word_keywords}
    phrases = [k for k in keywords if " " in k]

    exclusion = [normalize_text(k) for k in profile.exclusion_keywords if normalize_text(k)]
    regex_patterns = [re.compile(p, re.IGNORECASE) for p in profile.regex if p]

    return QueryVariants(
        profile=profile,
        normalized_query_texts=norm_texts,
        normalized_negative_texts=norm_neg,
        keywords=keywords,
        keyword_stem_patterns=stem_patterns,
        phrases=phrases,
        exclusion_keywords=exclusion,
        regex_patterns=regex_patterns,
    )
