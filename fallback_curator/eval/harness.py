"""Generic evaluation harness (spec §54-55): "before optimizing the
system, create a manually labeled benchmark... use it to grade every
retrieval strategy."

Unlike the internal validation this package's architecture was developed
against (a 9-topic benchmark built from a *different*, unrelated
project's own regex+LLM-verified ground truth -- see docs/JOURNEY.md),
this harness takes YOUR OWN ground truth: a list of `EvalCase` (a
QueryProfile + the set of utterance_ids you know are relevant). Build
`EvalCase`s by hand from a labeled sample, or from an existing label
column if you happen to have one (see `build_cases_from_labels` below,
which is exactly how the bundled sample dataset's demo ground truth is
built -- see examples/run_eval_demo.py).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fallback_curator.config import PipelineConfig, QueryProfile
from fallback_curator.eval import metrics as M
from fallback_curator.pipeline.lexical import LexicalIndex
from fallback_curator.pipeline.orchestrator import run_curation


@dataclass
class EvalCase:
    case_id: str
    profile: QueryProfile
    relevant_ids: set[str]  # HELD OUT ground truth -- never fed into `profile`
    held_in_ids: set[str] = field(default_factory=set)  # used as profile.positive_examples; excluded from grading


def build_cases_from_labels(
    corpus: pd.DataFrame,
    label_column: str,
    descriptions: dict[str, str] | None = None,
    keywords: dict[str, list[str]] | None = None,
    n_held_in: int = 3,
    max_examples: int = 200,
    seed: int = 42,
) -> list[EvalCase]:
    """Builds one EvalCase per distinct value in `label_column` (e.g. the
    bundled sample dataset's "topic" column). A small random sample of
    each label's members becomes `positive_examples` (held in, excluded
    from grading); the rest becomes the held-out ground truth. This is a
    convenience for demoing the harness against data you already have
    *some* labels for -- for a from-scratch benchmark, construct
    `EvalCase` objects directly instead (see docs/JOURNEY.md, spec §54)."""
    if label_column not in corpus.columns:
        raise ValueError(f"corpus has no column {label_column!r}; available: {list(corpus.columns)}")

    rng = np.random.default_rng(seed)
    cases = []
    for label, group in corpus.groupby(label_column):
        if label is None or str(label).lower() in ("background", "none", "nan"):
            continue
        ids = group["utterance_id"].tolist()
        texts = group["utterance_text"].tolist()
        order = rng.permutation(len(ids))
        ids = [ids[i] for i in order]
        texts = [texts[i] for i in order]

        held_in_ids = set(ids[:n_held_in])
        held_in_texts = texts[:n_held_in]
        relevant_ids = set(ids[n_held_in:])

        profile = QueryProfile(
            topic=str(label).replace("_", " "),
            description=(descriptions or {}).get(label, f"Content about {str(label).replace('_', ' ')}."),
            positive_examples=held_in_texts,
            keywords=(keywords or {}).get(label, []),
            max_examples=max_examples,
        )
        cases.append(EvalCase(case_id=str(label), profile=profile, relevant_ids=relevant_ids, held_in_ids=held_in_ids))
    return cases


def run_case(index: LexicalIndex, case: EvalCase, config: PipelineConfig) -> dict:
    t0 = time.time()
    result = run_curation(index, case.profile, config)
    elapsed = time.time() - t0

    sort_col = next((c for c in ("relevance_score", "cheap_score") if c in result.all_candidates), None)
    pool_ranked = list(result.all_candidates.sort_values(sort_col, ascending=False)["utterance_id"]) if sort_col else []
    pool_ranked = [q for q in pool_ranked if q not in case.held_in_ids]
    final_ranked = [q for q in result.curated["utterance_id"] if q not in case.held_in_ids]

    relevant = case.relevant_ids
    case_metrics = {
        "recall_at_pool": M.recall_at_k(pool_ranked, relevant, len(pool_ranked)),
        "recall_at_200": M.recall_at_k(pool_ranked, relevant, 200),
        "precision_at_final": M.precision_at_k(final_ranked, relevant, len(final_ranked)),
        "recall_at_final": M.recall_at_k(final_ranked, relevant, len(final_ranked)),
        "n_pool": len(pool_ranked),
        "n_final": len(final_ranked),
        "n_relevant_total": len(relevant),
        "diversity_ratio": M.diversity_ratio(list(result.curated["cluster_id"])) if len(result.curated) else float("nan"),
    }
    return {
        "case_id": case.case_id,
        "metrics": case_metrics,
        "funnel": M.funnel_reduction_ratios(result.funnel),
        "timing": {"wall_clock_sec": elapsed},
    }


def _aggregate(case_results: list[dict]) -> dict:
    keys = case_results[0]["metrics"].keys()
    agg = {}
    for k in keys:
        vals = [c["metrics"][k] for c in case_results if not math.isnan(c["metrics"][k])]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    agg["wall_clock_sec_total"] = float(sum(c["timing"]["wall_clock_sec"] for c in case_results))
    return agg


def run_eval(index: LexicalIndex, cases: list[EvalCase], config: PipelineConfig) -> dict:
    """Runs every case through the pipeline under one config and returns
    per-case + aggregate metrics -- spec §55's Recall@K/Precision@K/
    diversity table, for whatever benchmark you supply."""
    case_results = [run_case(index, c, config) for c in cases]
    return {"per_case": case_results, "aggregate": _aggregate(case_results), "n_cases": len(cases)}


# --------------------------------------------------------------------------
# Baseline variants, for comparing the proposed hybrid pipeline against
# cheaper alternatives (spec §55: "prove it, don't assume it").
# --------------------------------------------------------------------------

VARIANT_OVERRIDES: dict[str, dict] = {
    "keyword_only": {
        "retrieval": {"bm25_enabled": False, "tfidf_enabled": False, "fuzzy_enabled": False},
        "semantic": {"enabled": False},
    },
    "bm25_tfidf_only": {
        "retrieval": {"keyword_enabled": False, "phrase_matching_enabled": False, "fuzzy_enabled": False},
        "semantic": {"enabled": False},
    },
    "lexical_full": {"semantic": {"enabled": False}},
    "proposed": {},  # the full pipeline, config as-given
}


def make_variant_config(base_config: PipelineConfig, variant: str) -> PipelineConfig:
    """Applies one of `VARIANT_OVERRIDES` on top of `base_config`, always
    with verification forced off (verification cost is orders of
    magnitude different from the cheap stages -- compare it separately,
    deliberately, not folded into a baseline sweep)."""
    if variant not in VARIANT_OVERRIDES:
        raise ValueError(f"unknown variant {variant!r}; choices: {list(VARIANT_OVERRIDES)}")
    merged = base_config.model_dump()
    for section, overrides in VARIANT_OVERRIDES[variant].items():
        merged[section].update(overrides)
    merged["verification"]["enabled"] = False
    return PipelineConfig.model_validate(merged)


def run_variant_sweep(index: LexicalIndex, cases: list[EvalCase], base_config: PipelineConfig, variants: list[str] | None = None) -> dict:
    variants = variants or list(VARIANT_OVERRIDES)
    out = {}
    for v in variants:
        cfg = make_variant_config(base_config, v)
        out[v] = run_eval(index, cases, cfg)
    return out
