"""Data source protocol (spec §6.1's historical-table schema) + the
column-mapping / sampling helpers every backend shares.

The pipeline only ever depends on `DataSource.load_utterances()` returning
a DataFrame with these columns:

    utterance_id    unique identifier (required)
    utterance_text  the raw fallback utterance (required)
    session_id      optional
    message_id      optional
    event_date      optional (string or date-like; not parsed further)

Everything else in the package is written against exactly this shape, so
adding a new source (Elasticsearch, MongoDB, a REST API, a Kafka topic
dump) is: implement one method that returns a DataFrame with these
columns, done -- see docs/DATA_SOURCES.md for a worked example.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from fallback_curator.config import ColumnMap, DataSourceCfg

STANDARD_COLUMNS = ["utterance_id", "utterance_text", "session_id", "message_id", "event_date"]


@runtime_checkable
class DataSource(Protocol):
    def load_utterances(self) -> pd.DataFrame: ...


def apply_column_map(df: pd.DataFrame, column_map: ColumnMap) -> pd.DataFrame:
    """Renames YOUR source table's columns onto the standard schema and
    fills in any missing optional column with None. Raises a clear error
    if a REQUIRED column (utterance_id/utterance_text) isn't found,
    rather than silently producing an empty/broken pipeline downstream."""
    rename = {}
    for standard_name in STANDARD_COLUMNS:
        source_name = getattr(column_map, standard_name, None)
        if source_name and source_name in df.columns:
            rename[source_name] = standard_name

    out = df.rename(columns=rename)
    missing_required = [c for c in ("utterance_id", "utterance_text") if c not in out.columns]
    if missing_required:
        raise ValueError(
            f"Data source is missing required column(s) {missing_required} after applying "
            f"column_map={column_map.model_dump()}. Available source columns: {list(df.columns)}. "
            "Fix data_source.<backend>.column_map in your config -- see docs/DATA_SOURCES.md."
        )
    for col in STANDARD_COLUMNS:
        if col not in out.columns:
            out[col] = None

    out["utterance_id"] = out["utterance_id"].astype(str)
    out["utterance_text"] = out["utterance_text"].astype(str)
    return out[STANDARD_COLUMNS + [c for c in out.columns if c not in STANDARD_COLUMNS]]


def clean_utterances(df: pd.DataFrame) -> pd.DataFrame:
    """Drop null/empty utterances (spec §10's minimum Stage-0 requirement).
    Deeper cleaning -- Unicode/whitespace/punctuation normalization -- is
    `pipeline.normalize`'s job, run downstream of every data source
    uniformly rather than duplicated per-backend here."""
    out = df.copy()
    out = out[out["utterance_text"].notna()]
    out = out[out["utterance_text"].str.strip() != ""]
    return out.reset_index(drop=True)


def sample_corpus(
    df: pd.DataFrame, n: int | None, seed: int = 42, preserve_ids: set[str] | None = None
) -> pd.DataFrame:
    """Cap corpus size for fast iteration (the whole point of this
    project: cheap stages should let you run in seconds, not minutes,
    while tuning). If `preserve_ids` is given (e.g. your own known-
    relevant/ground-truth utterance_ids), those rows are always kept and
    only the remainder is randomly subsampled to fill the rest of `n` --
    otherwise a random sample could accidentally exclude exactly the rows
    you need to evaluate against."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if preserve_ids:
        keep_mask = df["utterance_id"].isin(preserve_ids)
        preserved, rest = df[keep_mask], df[~keep_mask]
        n_rest = max(0, n - len(preserved))
        if n_rest < len(rest):
            idx = rng.choice(len(rest), size=n_rest, replace=False)
            rest = rest.iloc[idx]
        out = pd.concat([preserved, rest], ignore_index=True)
    else:
        idx = rng.choice(len(df), size=n, replace=False)
        out = df.iloc[idx]
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def get_data_source(cfg: DataSourceCfg) -> DataSource:
    if cfg.backend == "local_file":
        from fallback_curator.data.local import LocalFileDataSource

        return LocalFileDataSource(cfg.local_file)
    if cfg.backend == "sqlite":
        from fallback_curator.data.sqlite_source import SQLiteDataSource

        return SQLiteDataSource(cfg.sqlite)
    if cfg.backend == "bigquery":
        from fallback_curator.data.bigquery_source import BigQueryDataSource

        return BigQueryDataSource(cfg.bigquery)
    if cfg.backend == "sqlalchemy":
        from fallback_curator.data.sqlalchemy_source import SqlAlchemyDataSource

        return SqlAlchemyDataSource(cfg.sqlalchemy)
    raise ValueError(f"Unknown data_source.backend: {cfg.backend!r}")
