"""Persistence for interactive runs (spec §41: curation_runs /
candidate_results / curated_examples). SQLite for small relational data
(run metadata, the curated set itself); the full candidate trace (every
row that survived to clustering, used by the UI's cluster-browser view)
is written as parquet per run rather than into SQLite row-by-row.

Artifacts live under `./artifacts/` relative to your CURRENT WORKING
DIRECTORY by default (this is a library, not a fixed project layout --
hardcoding a path relative to where the package itself is installed would
break under `pip install` into site-packages). Override with the
`FALLBACK_CURATOR_ARTIFACTS_DIR` environment variable, or pass
`artifacts_dir=` explicitly to any function here.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS curation_runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT,
  topic TEXT,
  query_profile_json TEXT,
  config_json TEXT,
  config_hash TEXT,
  corpus_size INTEGER,
  max_examples INTEGER,
  n_curated INTEGER,
  funnel_json TEXT,
  telemetry_json TEXT,
  wall_clock_sec REAL
);

CREATE TABLE IF NOT EXISTS curated_examples (
  run_id TEXT,
  utterance_id TEXT,
  utterance_text TEXT,
  cluster_id INTEGER,
  selection_rank INTEGER,
  cohesion_score REAL,
  separation_score REAL,
  final_score REAL,
  relevance_score REAL,
  lexical_score REAL,
  semantic_score REAL,
  acceptance_reason TEXT,
  retrieval_sources TEXT,
  verification_relevant INTEGER,
  verification_confidence REAL,
  verification_reason TEXT,
  PRIMARY KEY (run_id, utterance_id)
);
CREATE INDEX IF NOT EXISTS ix_curated_run ON curated_examples(run_id);
"""


def default_artifacts_dir() -> Path:
    return Path(os.environ.get("FALLBACK_CURATOR_ARTIFACTS_DIR", "artifacts"))


def _db_path(artifacts_dir: Path) -> Path:
    return artifacts_dir / "fallback_curator.db"


def _candidates_dir(artifacts_dir: Path) -> Path:
    return artifacts_dir / "runs"


@contextmanager
def connect(artifacts_dir: str | Path | None = None):
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
    db_path = _db_path(artifacts_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_run(result, artifacts_dir: str | Path | None = None) -> None:
    """`result` is a pipeline.CurationRunResult."""
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
    with connect(artifacts_dir) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO curation_runs "
            "(run_id, created_at, topic, query_profile_json, config_json, config_hash, "
            " corpus_size, max_examples, n_curated, funnel_json, telemetry_json, wall_clock_sec) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                result.run_id, result.started_at, result.profile.topic,
                json.dumps(result.profile.model_dump()), json.dumps(result.config.model_dump()),
                result.config.hash(), result.corpus_size, result.profile.max_examples,
                len(result.curated), json.dumps([f.__dict__ for f in result.funnel]),
                json.dumps(result.telemetry, default=str), result.wall_clock_sec,
            ),
        )
        conn.execute("DELETE FROM curated_examples WHERE run_id=?", (result.run_id,))
        cols = [
            "utterance_id", "utterance_text", "cluster_id", "selection_rank", "cohesion_score",
            "separation_score", "final_score", "relevance_score", "lexical_score", "semantic_score",
            "acceptance_reason", "retrieval_sources", "verification_relevant",
            "verification_confidence", "verification_reason",
        ]
        for row in result.curated.to_dict(orient="records"):
            vals = []
            for c in cols:
                v = row.get(c)
                if c == "retrieval_sources" and isinstance(v, list):
                    v = json.dumps(v)
                if c == "verification_relevant" and v is not None and not isinstance(v, bool):
                    v = None if (isinstance(v, float) and math.isnan(v)) else bool(v)
                vals.append(v)
            placeholders = ",".join(["?"] * (len(cols) + 1))
            conn.execute(
                f"INSERT INTO curated_examples (run_id,{','.join(cols)}) VALUES ({placeholders})",
                [result.run_id] + vals,
            )

    candidates_dir = _candidates_dir(artifacts_dir)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    result.all_candidates.to_parquet(candidates_dir / f"{result.run_id}_candidates.parquet")


def list_runs(limit: int = 50, artifacts_dir: str | Path | None = None) -> list[dict]:
    with connect(artifacts_dir) as conn:
        rows = conn.execute(
            "SELECT run_id, created_at, topic, corpus_size, max_examples, n_curated, wall_clock_sec "
            "FROM curation_runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_run(run_id: str, artifacts_dir: str | Path | None = None) -> dict | None:
    with connect(artifacts_dir) as conn:
        row = conn.execute("SELECT * FROM curation_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        run = dict(row)
        examples = conn.execute(
            "SELECT * FROM curated_examples WHERE run_id=? ORDER BY selection_rank", (run_id,)
        ).fetchall()
        curated_examples = [dict(e) for e in examples]
        for ex in curated_examples:
            # retrieval_sources was JSON-encoded to a string for SQLite storage
            # -- decode it back to a list so this matches a fresh (never-
            # stored) run's shape (the UI's renderExamples() does `.map()`
            # over a real list).
            if isinstance(ex.get("retrieval_sources"), str):
                try:
                    ex["retrieval_sources"] = json.loads(ex["retrieval_sources"])
                except (json.JSONDecodeError, TypeError):
                    ex["retrieval_sources"] = []
            # SQLite has no native bool -- verification_relevant round-trips
            # as an int 0/1 (or None); restore the real bool for API
            # consistency with a fresh run's response.
            if ex.get("verification_relevant") is not None:
                ex["verification_relevant"] = bool(ex["verification_relevant"])
        run["curated_examples"] = curated_examples
        run["funnel"] = json.loads(run["funnel_json"])
        run["telemetry"] = json.loads(run["telemetry_json"])
        run["query_profile"] = json.loads(run["query_profile_json"])
        run["config"] = json.loads(run["config_json"])
        return run


def load_candidates_parquet(run_id: str, artifacts_dir: str | Path | None = None):
    import pandas as pd

    artifacts_dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
    path = _candidates_dir(artifacts_dir) / f"{run_id}_candidates.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def delete_run(run_id: str, artifacts_dir: str | Path | None = None) -> None:
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
    with connect(artifacts_dir) as conn:
        conn.execute("DELETE FROM curation_runs WHERE run_id=?", (run_id,))
        conn.execute("DELETE FROM curated_examples WHERE run_id=?", (run_id,))
    p = _candidates_dir(artifacts_dir) / f"{run_id}_candidates.parquet"
    if p.exists():
        p.unlink()
