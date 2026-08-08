"""Local interactive UI (spec §34 Analyst Review + §48-49 visualization/
cluster-review). FastAPI + a static vanilla-JS frontend -- no build step,
so `fallback-curator serve` is the entire deployment story.

Corpus + LexicalIndex are built ONCE at process startup and held resident
in memory -- rebuilding a BM25/TF-IDF index per request would waste the
"cheap index, expensive per-query cost only for what's needed" property
the whole architecture is built around. Analyst queries against the
resident index run synchronously (typically a few seconds without
verification), which keeps this server simple -- no job queue.

Verification (Stage 12) is the one deliberately-slow, deliberately-opt-in
action -- exposed as its own endpoint, called only when an analyst asks
for it.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fallback_curator import store
from fallback_curator.config import PipelineConfig, QueryProfile, load_pipeline_config
from fallback_curator.corpus import build_index, load_and_prepare_corpus
from fallback_curator.eval import build_cases_from_labels
from fallback_curator.pipeline.clustering import ClusterInfo
from fallback_curator.pipeline.orchestrator import CurationRunResult, run_curation
from fallback_curator.pipeline.verification import verify_candidates

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CONFIG = os.environ.get("FALLBACK_CURATOR_CONFIG", "balanced")

app = FastAPI(title="fallback-curator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_STATE: dict = {"index": None, "corpus_stats": None, "config": None, "example_profiles": []}


def _ensure_state():
    if _STATE["index"] is not None:
        return _STATE
    t0 = time.time()
    cfg = load_pipeline_config(DEFAULT_CONFIG)
    corpus, stats = load_and_prepare_corpus(cfg)
    index = build_index(corpus, cfg)

    example_profiles = []
    if "topic" in corpus.columns:
        try:
            cases = build_cases_from_labels(corpus, label_column="topic", n_held_in=3, max_examples=cfg.selection.max_examples)
            example_profiles = [c.profile for c in cases]
        except Exception:  # noqa: BLE001
            example_profiles = []

    _STATE.update(
        index=index,
        config=cfg,
        example_profiles=example_profiles,
        corpus_stats={
            **stats,
            "build_seconds": round(time.time() - t0, 2),
            "index_build_seconds": round(index.build_seconds, 3),
            "config_profile": cfg.profile,
        },
    )
    return _STATE


@app.on_event("startup")
def _startup():
    _ensure_state()


# ---------------------------------------------------------------- schemas
class RunRequest(BaseModel):
    topic: str
    description: str = ""
    intent: str = ""
    synthetic_examples: list[str] = []
    positive_examples: list[str] = []
    negative_examples: list[str] = []
    keywords: list[str] = []
    exclusion_keywords: list[str] = []
    max_examples: int = 200
    preset: str = "balanced"
    config_overrides: dict | None = None


# ------------------------------------------------------------------ views
def _cluster_info_to_dict(c: ClusterInfo) -> dict:
    return {
        "cluster_id": c.cluster_id, "size": c.size, "cohesion": round(c.cohesion, 3),
        "representative_examples": c.representative_examples, "dominant_keywords": c.dominant_keywords,
        "is_noise_singleton": c.is_noise_singleton,
    }


def _clean_records(records: list[dict]) -> list[dict]:
    for r in records:
        for k, v in list(r.items()):
            if isinstance(v, float) and np.isnan(v):
                r[k] = None
            elif isinstance(v, np.integer):
                r[k] = int(v)
            elif isinstance(v, np.floating):
                r[k] = float(v)
    return records


def _result_to_dict(result: CurationRunResult) -> dict:
    curated_cols = [
        "utterance_id", "utterance_text", "cluster_id", "selection_rank", "cohesion_score",
        "separation_score", "final_score", "relevance_score", "lexical_score", "semantic_score",
        "phrase_score", "keyword_coverage", "acceptance_reason", "retrieval_sources",
        "verification_relevant", "verification_confidence", "verification_reason",
    ]
    present_cols = [c for c in curated_cols if c in result.curated.columns]
    curated_records = _clean_records(result.curated[present_cols].to_dict(orient="records"))

    curated_cluster_ids = set(result.curated["cluster_id"]) if len(result.curated) else set()
    return {
        "run_id": result.run_id,
        "profile": result.profile.model_dump(),
        "config": result.config.model_dump(),
        "corpus_size": result.corpus_size,
        "funnel": [f.__dict__ for f in result.funnel],
        "n_curated": len(result.curated),
        "curated": curated_records,
        "clusters": [_cluster_info_to_dict(c) for c in result.cluster_infos if c.cluster_id in curated_cluster_ids],
        "telemetry": result.telemetry,
        "started_at": result.started_at, "finished_at": result.finished_at,
        "wall_clock_sec": round(result.wall_clock_sec, 2),
    }


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/corpus")
def corpus_info():
    state = _ensure_state()
    return state["corpus_stats"]


@app.get("/api/presets")
def presets():
    return {name: load_pipeline_config(name).model_dump() for name in ("balanced", "precision", "discovery")}


@app.get("/api/example_profiles")
def example_profiles():
    """Ready-to-run QueryProfiles derived from your loaded corpus, IF it
    has a label-like column (e.g. the bundled sample dataset's "topic"
    column). Empty for real-world data with no existing labels -- that's
    expected, not an error; fill in the analyst-input form manually."""
    state = _ensure_state()
    return [p.model_dump() for p in state["example_profiles"]]


@app.post("/api/runs")
def create_run(req: RunRequest):
    state = _ensure_state()
    index = state["index"]
    profile = QueryProfile(
        topic=req.topic, description=req.description, intent=req.intent,
        synthetic_examples=req.synthetic_examples, positive_examples=req.positive_examples,
        negative_examples=req.negative_examples, keywords=req.keywords,
        exclusion_keywords=req.exclusion_keywords, max_examples=req.max_examples,
    )
    cfg = load_pipeline_config(req.preset)
    if req.config_overrides:
        merged = cfg.model_dump()
        for section, overrides in req.config_overrides.items():
            if section in merged and isinstance(merged[section], dict):
                merged[section].update(overrides)
        cfg = PipelineConfig.model_validate(merged)
    merged = cfg.model_dump()
    merged["selection"]["max_examples"] = req.max_examples
    cfg = PipelineConfig.model_validate(merged)

    try:
        result = run_curation(index, profile, cfg)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    store.save_run(result)
    return _result_to_dict(result)


@app.get("/api/runs")
def list_runs(limit: int = 50):
    return store.list_runs(limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return run


@app.get("/api/runs/{run_id}/candidates")
def get_run_candidates(run_id: str, limit: int = 2000):
    df = store.load_candidates_parquet(run_id)
    if df is None:
        raise HTTPException(404, "candidate trace not found for this run")
    cols = [
        "utterance_id", "utterance_text", "cluster_id", "cohesion_score", "relevance_score",
        "semantic_score", "lexical_score", "phrase_score", "keyword_coverage", "retrieval_sources",
    ]
    present = [c for c in cols if c in df.columns]
    return _clean_records(df[present].head(limit).to_dict(orient="records"))


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str):
    store.delete_run(run_id)
    return {"ok": True}


@app.post("/api/runs/{run_id}/verify")
def verify_run(run_id: str):
    """The one deliberately-slow, opt-in action (Stage 12). Calls your
    configured OpenAI-compatible endpoint -- can take from a few seconds
    to a couple minutes depending on max_candidates/model."""
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    import pandas as pd

    df = pd.DataFrame(run["curated_examples"])
    if len(df) == 0:
        raise HTTPException(400, "run has no curated examples to verify")
    profile = QueryProfile.model_validate(run["query_profile"])
    cfg = PipelineConfig.model_validate(run["config"])
    verification_cfg = cfg.verification.model_copy(update={"enabled": True, "max_candidates": len(df)})

    try:
        verified, telemetry = verify_candidates(df, profile, verification_cfg, cfg.models.llm)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    return {"run_id": run_id, "verified": _clean_records(verified.to_dict(orient="records")), "telemetry": telemetry}


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
