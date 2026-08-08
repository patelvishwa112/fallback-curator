"""Round-trip tests for fallback_curator/store.py's SQLite persistence --
in particular the two "shape must match a fresh run's API response" bugs
found while building the original prototype's UI: retrieval_sources
(JSON-encoded for SQLite) and verification_relevant (SQLite has no native
bool) must come back out looking the same as they did going in, not as a
stringified list or a 0/1 int, because app.js relies on a real list
(`.map()`) and a real bool (`=== true`).
"""
from __future__ import annotations

import types

import pandas as pd
import pytest

from fallback_curator import store
from fallback_curator.config import PipelineConfig, QueryProfile
from fallback_curator.pipeline import FunnelStep


@pytest.fixture
def artifacts_dir(tmp_path):
    return tmp_path / "artifacts"


def _fake_result(run_id="testrun1"):
    profile = QueryProfile(topic="t", description="d", max_examples=10)
    cfg = PipelineConfig()
    curated = pd.DataFrame({
        "utterance_id": ["a", "b"],
        "utterance_text": ["hello a", "hello b"],
        "cluster_id": [0, 1],
        "selection_rank": [1, 2],
        "cohesion_score": [0.9, 0.5],
        "separation_score": [1.0, 0.8],
        "final_score": [0.95, 0.6],
        "relevance_score": [0.9, 0.5],
        "lexical_score": [0.8, 0.4],
        "semantic_score": [0.7, 0.3],
        "acceptance_reason": ["coverage", "coverage"],
        "retrieval_sources": [["bm25", "tfidf"], ["keyword"]],
        "verification_relevant": [True, False],
        "verification_confidence": [0.9, 0.2],
        "verification_reason": ["looks right", "off topic"],
    })
    all_candidates = curated.copy()
    return types.SimpleNamespace(
        run_id=run_id, profile=profile, config=cfg,
        funnel=[FunnelStep("historical_corpus", 100), FunnelStep("final_curated", 2)],
        curated=curated, cluster_infos=[], all_candidates=all_candidates,
        telemetry={"ok": True}, corpus_size=100,
        started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z",
        wall_clock_sec=1.23,
    )


def test_retrieval_sources_round_trips_as_a_list(artifacts_dir):
    store.save_run(_fake_result(), artifacts_dir=artifacts_dir)
    run = store.get_run("testrun1", artifacts_dir=artifacts_dir)
    sources = [e["retrieval_sources"] for e in run["curated_examples"]]
    for s in sources:
        assert isinstance(s, list), f"expected a list, got {type(s)}: {s!r}"
    assert ["bm25", "tfidf"] in sources


def test_verification_relevant_round_trips_as_real_bool(artifacts_dir):
    store.save_run(_fake_result(), artifacts_dir=artifacts_dir)
    run = store.get_run("testrun1", artifacts_dir=artifacts_dir)
    by_id = {e["utterance_id"]: e for e in run["curated_examples"]}
    assert by_id["a"]["verification_relevant"] is True
    assert by_id["b"]["verification_relevant"] is False


def test_list_runs_and_delete_run(artifacts_dir):
    store.save_run(_fake_result("run_a"), artifacts_dir=artifacts_dir)
    store.save_run(_fake_result("run_b"), artifacts_dir=artifacts_dir)
    runs = store.list_runs(artifacts_dir=artifacts_dir)
    assert {r["run_id"] for r in runs} == {"run_a", "run_b"}

    store.delete_run("run_a", artifacts_dir=artifacts_dir)
    runs = store.list_runs(artifacts_dir=artifacts_dir)
    assert {r["run_id"] for r in runs} == {"run_b"}
    assert store.get_run("run_a", artifacts_dir=artifacts_dir) is None


def test_load_candidates_parquet_round_trip(artifacts_dir):
    result = _fake_result("run_c")
    store.save_run(result, artifacts_dir=artifacts_dir)
    df = store.load_candidates_parquet("run_c", artifacts_dir=artifacts_dir)
    assert df is not None
    assert set(df["utterance_id"]) == {"a", "b"}


def test_load_candidates_parquet_missing_run_returns_none(artifacts_dir):
    assert store.load_candidates_parquet("does-not-exist", artifacts_dir=artifacts_dir) is None
