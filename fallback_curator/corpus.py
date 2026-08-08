"""High-level convenience: config -> prepared corpus -> ready-to-query
index, in two calls. This is the fast path most users want; each piece
(`get_data_source`, `prepare_corpus_frame`, `LexicalIndex`) is also usable
directly if you need more control.
"""
from __future__ import annotations

import pandas as pd

from fallback_curator.config import PipelineConfig
from fallback_curator.data import get_data_source, sample_corpus
from fallback_curator.pipeline.lexical import LexicalIndex
from fallback_curator.pipeline.normalize import prepare_corpus_frame


def load_and_prepare_corpus(
    config: PipelineConfig, preserve_ids: set[str] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Loads from whichever `data_source.backend` your config names,
    optionally subsamples for fast iteration (`data_source.sample_size`),
    then runs Stage 0 normalization. Returns (prepared_df, stats_dict)."""
    source = get_data_source(config.data_source)
    df = source.load_utterances()
    n_raw = len(df)

    df = sample_corpus(
        df, config.data_source.sample_size, config.data_source.sample_seed, preserve_ids=preserve_ids
    )
    n_after_sampling = len(df)

    prepped, n_dropped = prepare_corpus_frame(df)
    stats = {
        "n_raw": n_raw,
        "n_after_sampling": n_after_sampling,
        "n_after_normalize": len(prepped),
        "n_dropped_low_signal": n_dropped,
    }
    return prepped, stats


def build_index(prepared_corpus: pd.DataFrame, config: PipelineConfig) -> LexicalIndex:
    """Builds the lexical (BM25/TF-IDF/keyword) index ONCE per corpus --
    reuse the returned index across many analyst queries rather than
    rebuilding it per query."""
    return LexicalIndex(prepared_corpus, config.retrieval)
