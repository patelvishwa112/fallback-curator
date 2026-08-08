"""Stages 2-4: cheap candidate generation, cheap scoring, candidate
reduction (spec §12-15). Everything in this module is pure text/sparse-
matrix arithmetic -- no embeddings, no LLM calls -- and is built to run
against the FULL historical corpus, because this is the stage responsible
for the "10,000,000 -> 250,000" cut (spec §13).

`LexicalIndex` is fit ONCE per corpus (§40's "partition/cluster the table
so you don't recompute this per query" idea, done in-process instead of in
BigQuery). Each analyst query is then a cheap `.search(...)` call against
the prebuilt index.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from fallback_curator.config import RetrievalCfg
from fallback_curator.pipeline.query import QueryVariants

_TOKEN_PATTERN = r"(?u)\b\w+\b"

# Analyst-input boilerplate (spec §7's own suggested phrasing -- "Customer
# wants information about X", "Questions about X and Y") is near-universal
# across EVERY query regardless of topic, so it carries no topical signal
# for lexical retrieval -- but it isn't in sklearn's generic English
# stopword list. Left in, it inflated BM25/TF-IDF scores for off-topic
# docs that merely share the word "customer" or "questions" with the
# analyst's own template phrasing (see docs/JOURNEY.md, "generic
# analyst-template words leak into lexical matching"). Only affects the
# lexical vectorizers' vocabulary -- stored text is never touched.
_TEMPLATE_STOPWORDS = {
    "customer", "customers", "want", "wants", "wanted", "needs", "need", "needed",
    "information", "info", "guidance", "regarding", "please", "help", "assist",
    "question", "questions", "ask", "asks", "asking", "asked", "answer", "answers",
    "content", "response", "chatbot", "bot", "user", "users", "utterance", "utterances",
}
_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) | _TEMPLATE_STOPWORDS)


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


@dataclass
class LexicalIndex:
    corpus: pd.DataFrame  # must have normalized_text, token_count columns
    cfg: RetrievalCfg
    count_vec: CountVectorizer = field(init=False)
    X_count: sp.csr_matrix = field(init=False)
    doc_len: np.ndarray = field(init=False)
    avgdl: float = field(init=False)
    df_counts: np.ndarray = field(init=False)
    idf: np.ndarray = field(init=False)
    tfidf_vec: TfidfVectorizer = field(init=False)
    X_tfidf: sp.csr_matrix = field(init=False)
    build_seconds: float = field(init=False, default=0.0)

    def __post_init__(self):
        t0 = time.time()
        texts = self.corpus["normalized_text"].tolist()

        self.count_vec = CountVectorizer(token_pattern=_TOKEN_PATTERN, stop_words=_STOP_WORDS, min_df=1)
        self.X_count = self.count_vec.fit_transform(texts).tocsr()
        self.doc_len = np.asarray(self.X_count.sum(axis=1)).ravel()
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        self.df_counts = np.asarray((self.X_count > 0).sum(axis=0)).ravel()
        n = self.X_count.shape[0]
        # BM25 IDF (Robertson-Walker, +1 floor so common terms don't go negative)
        self.idf = np.log((n - self.df_counts + 0.5) / (self.df_counts + 0.5) + 1.0)

        self.tfidf_vec = TfidfVectorizer(
            token_pattern=_TOKEN_PATTERN, stop_words=_STOP_WORDS, min_df=1,
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self.X_tfidf = self.tfidf_vec.fit_transform(texts).tocsr()
        self.build_seconds = time.time() - t0

    @property
    def n_docs(self) -> int:
        return self.X_count.shape[0]

    # ---- Set B: BM25 ----
    def bm25_scores(self, query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_tokens = self.count_vec.build_analyzer()(query_text)
        vocab = self.count_vec.vocabulary_
        term_ids = sorted({vocab[t] for t in q_tokens if t in vocab})
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not term_ids:
            return scores
        sub = self.X_count[:, term_ids].toarray().astype(np.float32)  # (N, |terms|)
        denom_norm = 1 - b + b * (self.doc_len / max(self.avgdl, 1e-9))
        for j, tid in enumerate(term_ids):
            tf = sub[:, j]
            scores += self.idf[tid] * (tf * (k1 + 1)) / (tf + k1 * denom_norm)
        return scores

    def bm25_scores_multi(self, query_texts: list[str]) -> np.ndarray:
        """Max BM25 across several query variants (multi-prototype idea,
        spec §20, applied at the lexical stage too)."""
        if not query_texts:
            return np.zeros(self.n_docs, dtype=np.float32)
        mat = np.vstack([self.bm25_scores(q) for q in query_texts])
        return mat.max(axis=0)

    # ---- Set B2: TF-IDF cosine ----
    def tfidf_max_sim(self, query_texts: list[str]) -> np.ndarray:
        if not query_texts:
            return np.zeros(self.n_docs, dtype=np.float32)
        qv = self.tfidf_vec.transform(query_texts)
        sims = cosine_similarity(qv, self.X_tfidf)  # (|queries|, N)
        return sims.max(axis=0).astype(np.float32)

    # ---- Set A / keyword coverage ----
    def keyword_hit_matrix(self, keyword_patterns: dict) -> np.ndarray:
        """Boolean (N, |keywords|) matrix: does keyword k's stem-regex
        appear in doc i's normalized text."""
        texts = self.corpus["normalized_text"]
        if not keyword_patterns:
            return np.zeros((self.n_docs, 0), dtype=bool)
        cols = []
        for pat in keyword_patterns.values():
            cols.append(texts.str.contains(pat, regex=True, na=False).to_numpy())
        return np.column_stack(cols)

    # ---- Set D: phrase matching ----
    def phrase_hit_matrix(self, phrases: list[str]) -> np.ndarray:
        texts = self.corpus["normalized_text"]
        if not phrases:
            return np.zeros((self.n_docs, 0), dtype=bool)
        cols = [texts.str.contains(re_escape_literal(p), regex=True, na=False).to_numpy() for p in phrases]
        return np.column_stack(cols)

    # ---- Set C: fuzzy matching ----
    def fuzzy_scores(self, terms: list[str], score_cutoff: float, limit_docs: int | None = None) -> np.ndarray:
        """Max rapidfuzz token_set_ratio (0-100) between any query term/
        phrase and each doc's normalized text -- the misspelling-tolerant
        path (spec §12.5, §44: "clos account", "savng account").
        `limit_docs`, if set, restricts the comparison to the first N corpus
        rows (used for timing experiments; default None = full corpus)."""
        texts = self.corpus["normalized_text"].tolist()
        if limit_docs is not None:
            texts = texts[:limit_docs]
        n = len(texts)
        scores = np.zeros(n, dtype=np.float32)
        if not terms:
            return scores if limit_docs is None else np.pad(scores, (0, self.n_docs - n))
        for term in terms:
            row = process.cdist([term], texts, scorer=fuzz.token_set_ratio, score_cutoff=score_cutoff, workers=-1)[0]
            scores = np.maximum(scores, row.astype(np.float32))
        if limit_docs is not None and n < self.n_docs:
            scores = np.pad(scores, (0, self.n_docs - n))
        return scores


import re as _re


def re_escape_literal(phrase: str) -> str:
    return r"\b" + r"\s+".join(_re.escape(w) for w in phrase.split()) + r"\b"


@dataclass
class CandidateSet:
    candidates: pd.DataFrame  # index into corpus + all cheap scores + cheap_score + retrieval_sources
    set_sizes: dict
    timings: dict


def generate_candidates(index: LexicalIndex, qv: QueryVariants, cfg: RetrievalCfg) -> CandidateSet:
    timings = {}
    n = index.n_docs
    t0 = time.time()

    # Pseudo-keywords fallback: if the analyst gave none, derive a handful
    # from the query texts' own top TF-IDF terms so the pipeline still
    # works on minimal input (spec §7: keywords are optional).
    keywords = qv.keywords
    keyword_patterns = dict(qv.keyword_stem_patterns)
    if not keywords and qv.normalized_query_texts:
        keywords, keyword_patterns = _derive_pseudo_keywords(index, qv.normalized_query_texts)

    bm25 = index.bm25_scores_multi(qv.normalized_query_texts) if cfg.bm25_enabled else np.zeros(n)
    t_bm25 = time.time()
    timings["bm25_sec"] = t_bm25 - t0

    tfidf_sim = index.tfidf_max_sim(qv.normalized_query_texts) if cfg.tfidf_enabled else np.zeros(n)
    t_tfidf = time.time()
    timings["tfidf_sec"] = t_tfidf - t_bm25

    kw_hits = index.keyword_hit_matrix(keyword_patterns) if cfg.keyword_enabled else np.zeros((n, 0), dtype=bool)
    keyword_coverage = kw_hits.mean(axis=1) if kw_hits.shape[1] else np.zeros(n)
    any_keyword_hit = kw_hits.any(axis=1) if kw_hits.shape[1] else np.zeros(n, dtype=bool)
    t_kw = time.time()
    timings["keyword_sec"] = t_kw - t_tfidf

    phrases = list(dict.fromkeys(qv.phrases + [p for p in qv.normalized_query_texts if 1 < len(p.split()) <= 4]))
    phrase_hits_mat = index.phrase_hit_matrix(phrases) if cfg.phrase_matching_enabled else np.zeros((n, 0), dtype=bool)
    phrase_score = phrase_hits_mat.mean(axis=1) if phrase_hits_mat.shape[1] else np.zeros(n)
    any_phrase_hit = phrase_hits_mat.any(axis=1) if phrase_hits_mat.shape[1] else np.zeros(n, dtype=bool)
    t_phrase = time.time()
    timings["phrase_sec"] = t_phrase - t_kw

    fuzzy_terms = list(dict.fromkeys(keywords + qv.phrases))[:12]  # cap terms, not docs -- keeps this cheap
    fuzzy_raw = index.fuzzy_scores(fuzzy_terms, cfg.fuzzy_score_cutoff) if (cfg.fuzzy_enabled and fuzzy_terms) else np.zeros(n)
    any_fuzzy_hit = fuzzy_raw >= cfg.fuzzy_score_cutoff
    fuzzy_score = fuzzy_raw / 100.0
    t_fuzzy = time.time()
    timings["fuzzy_sec"] = t_fuzzy - t_phrase

    # regex (analyst-provided, spec's "Must include" / explicit patterns)
    any_regex_hit = np.zeros(n, dtype=bool)
    if qv.regex_patterns:
        texts = index.corpus["normalized_text"]
        for pat in qv.regex_patterns:
            any_regex_hit |= texts.str.contains(pat, regex=True, na=False).to_numpy()

    bm25_top = _top_k_mask(bm25, cfg.bm25_top_k) if cfg.bm25_enabled else np.zeros(n, dtype=bool)
    tfidf_top = _top_k_mask(tfidf_sim, cfg.tfidf_top_k) if cfg.tfidf_enabled else np.zeros(n, dtype=bool)
    fuzzy_top = any_fuzzy_hit if cfg.fuzzy_enabled else np.zeros(n, dtype=bool)

    union_mask = bm25_top | tfidf_top | any_keyword_hit | any_phrase_hit | fuzzy_top | any_regex_hit
    set_sizes = {
        "bm25": int(bm25_top.sum()), "tfidf": int(tfidf_top.sum()),
        "keyword": int(any_keyword_hit.sum()), "phrase": int(any_phrase_hit.sum()),
        "fuzzy": int(fuzzy_top.sum()), "regex": int(any_regex_hit.sum()),
        "union": int(union_mask.sum()),
    }

    idx = np.where(union_mask)[0]
    cand = index.corpus.iloc[idx].copy().reset_index(drop=True)
    cand["lexical_bm25_raw"] = bm25[idx]
    cand["lexical_score"] = _minmax(bm25[idx])
    cand["tfidf_score"] = tfidf_sim[idx]
    cand["phrase_score"] = phrase_score[idx]
    cand["keyword_coverage"] = keyword_coverage[idx]
    cand["fuzzy_score"] = fuzzy_score[idx]

    sources = []
    for i in idx:
        s = []
        if bm25_top[i]:
            s.append("bm25")
        if tfidf_top[i]:
            s.append("tfidf")
        if any_keyword_hit[i]:
            s.append("keyword")
        if any_phrase_hit[i]:
            s.append("phrase")
        if fuzzy_top[i]:
            s.append("fuzzy")
        if any_regex_hit[i]:
            s.append("regex")
        sources.append(s)
    cand["retrieval_sources"] = sources

    # blend bm25 (rank-based signal) and tfidf-cosine (magnitude-based
    # signal) into one lexical_score so short docs with few BM25 terms
    # still get useful credit from cosine similarity
    cand["lexical_score"] = 0.5 * cand["lexical_score"] + 0.5 * cand["tfidf_score"]

    weight_lexical = cfg.weight_lexical
    weight_phrase = cfg.weight_phrase
    weight_kw = cfg.weight_keyword_coverage
    weight_fuzzy = cfg.weight_fuzzy
    is_short = cand["token_count"] <= cfg.short_utterance_token_threshold
    boost = cfg.short_utterance_lexical_boost
    lex_w = np.where(is_short, weight_lexical + boost, weight_lexical)
    total_w = lex_w + weight_phrase + weight_kw + weight_fuzzy
    cand["cheap_score"] = (
        lex_w * cand["lexical_score"]
        + weight_phrase * cand["phrase_score"]
        + weight_kw * cand["keyword_coverage"]
        + weight_fuzzy * cand["fuzzy_score"]
    ) / total_w

    # exclusion keywords: hard drop (spec §45 "Must exclude")
    if qv.exclusion_keywords:
        texts = cand["normalized_text"]
        excl_mask = np.zeros(len(cand), dtype=bool)
        for ek in qv.exclusion_keywords:
            excl_mask |= texts.str.contains(re_escape_literal(ek), regex=True, na=False).to_numpy()
        n_excluded = int(excl_mask.sum())
        cand = cand[~excl_mask].reset_index(drop=True)
        set_sizes["excluded_by_exclusion_keywords"] = n_excluded

    cand = cand.sort_values("cheap_score", ascending=False).reset_index(drop=True)
    timings["total_sec"] = time.time() - t0
    return CandidateSet(candidates=cand, set_sizes=set_sizes, timings=timings)


def _derive_pseudo_keywords(index: LexicalIndex, query_texts: list[str], top_n: int = 6):
    qv = index.tfidf_vec.transform(query_texts)
    scores = np.asarray(qv.sum(axis=0)).ravel()
    top_idx = np.argsort(-scores)[:top_n]
    inv_vocab = np.array(index.tfidf_vec.get_feature_names_out())
    terms = [t for t in inv_vocab[top_idx] if scores[np.where(inv_vocab == t)[0][0]] > 0 and " " not in t]
    from fallback_curator.pipeline.query import stem_regex

    patterns = {t: stem_regex(t) for t in terms}
    return terms, patterns


def _top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    n = len(scores)
    if k >= n:
        return scores > 0
    pos_count = int((scores > 0).sum())
    k = min(k, pos_count)
    if k <= 0:
        return np.zeros(n, dtype=bool)
    idx = np.argpartition(-scores, k - 1)[:k]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask & (scores > 0)


def reduce_candidates(cand: pd.DataFrame, cfg: RetrievalCfg) -> pd.DataFrame:
    """Stage 4: keep only the strongest candidates before anything
    embedding-based touches them (spec §15)."""
    if cfg.reduction_strategy == "top_k":
        return cand.head(cfg.candidate_cap).reset_index(drop=True)
    if cfg.reduction_strategy == "percentile":
        if len(cand) == 0:
            return cand
        thresh = np.percentile(cand["cheap_score"], cfg.candidate_percentile)
        return cand[cand["cheap_score"] >= thresh].reset_index(drop=True)
    if cfg.reduction_strategy == "threshold":
        return cand[cand["cheap_score"] >= cfg.candidate_score_threshold].reset_index(drop=True)
    raise ValueError(f"unknown reduction_strategy {cfg.reduction_strategy}")
