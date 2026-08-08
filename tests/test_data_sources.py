import sqlite3

import pandas as pd
import pytest

from fallback_curator.config import ColumnMap, DataSourceCfg, LocalFileSourceCfg, SqliteSourceCfg
from fallback_curator.data import apply_column_map, clean_utterances, get_data_source, sample_corpus
from fallback_curator.data.local import LocalFileDataSource
from fallback_curator.data.sqlite_source import SQLiteDataSource


def test_apply_column_map_renames_and_fills_missing_optional():
    df = pd.DataFrame({"id": ["a", "b"], "text": ["hello", "world"]})
    cm = ColumnMap(utterance_id="id", utterance_text="text", session_id=None, message_id=None, event_date=None)
    out = apply_column_map(df, cm)
    assert list(out.columns[:5]) == ["utterance_id", "utterance_text", "session_id", "message_id", "event_date"]
    assert out["session_id"].isna().all()


def test_apply_column_map_raises_clear_error_on_missing_required_column():
    df = pd.DataFrame({"text": ["hello"]})
    cm = ColumnMap(utterance_id="id_that_does_not_exist")
    with pytest.raises(ValueError, match="missing required column"):
        apply_column_map(df, cm)


def test_clean_utterances_drops_null_and_empty():
    df = pd.DataFrame({
        "utterance_id": ["a", "b", "c"],
        "utterance_text": ["hello", None, "   "],
        "session_id": [None] * 3, "message_id": [None] * 3, "event_date": [None] * 3,
    })
    out = clean_utterances(df)
    assert len(out) == 1
    assert out.iloc[0]["utterance_text"] == "hello"


def test_sample_corpus_no_op_when_n_is_none_or_larger_than_corpus():
    df = pd.DataFrame({"utterance_id": [f"u{i}" for i in range(10)]})
    assert len(sample_corpus(df, None, seed=1)) == 10
    assert len(sample_corpus(df, 100, seed=1)) == 10


def test_sample_corpus_respects_n_and_preserves_ids():
    df = pd.DataFrame({"utterance_id": [f"u{i}" for i in range(100)]})
    preserve = {"u0", "u1", "u2"}
    out = sample_corpus(df, n=10, seed=1, preserve_ids=preserve)
    assert len(out) == 10
    assert preserve.issubset(set(out["utterance_id"]))


def test_sample_corpus_is_deterministic_given_seed():
    df = pd.DataFrame({"utterance_id": [f"u{i}" for i in range(50)]})
    a = sample_corpus(df, n=10, seed=7)
    b = sample_corpus(df, n=10, seed=7)
    assert list(a["utterance_id"]) == list(b["utterance_id"])


def test_local_file_data_source_csv(tmp_path):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({
        "my_id": ["a", "b"], "my_text": ["hello there", "how are you"],
    }).to_csv(csv_path, index=False)

    cfg = LocalFileSourceCfg(
        path=str(csv_path), format="csv",
        column_map=ColumnMap(utterance_id="my_id", utterance_text="my_text", session_id=None, message_id=None, event_date=None),
    )
    source = LocalFileDataSource(cfg)
    df = source.load_utterances()
    assert len(df) == 2
    assert set(df["utterance_id"]) == {"a", "b"}


def test_local_file_data_source_missing_file_raises_clear_error(tmp_path):
    cfg = LocalFileSourceCfg(path=str(tmp_path / "nope.csv"))
    with pytest.raises(FileNotFoundError):
        LocalFileDataSource(cfg).load_utterances()


def test_sqlite_data_source(tmp_path):
    db_path = tmp_path / "test.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE logs (uid TEXT, txt TEXT)")
        conn.execute("INSERT INTO logs VALUES ('a', 'hello')")
        conn.execute("INSERT INTO logs VALUES ('b', 'world')")
        conn.commit()

    cfg = SqliteSourceCfg(
        db_path=str(db_path), table="logs",
        column_map=ColumnMap(utterance_id="uid", utterance_text="txt", session_id=None, message_id=None, event_date=None),
    )
    df = SQLiteDataSource(cfg).load_utterances()
    assert len(df) == 2
    assert set(df["utterance_text"]) == {"hello", "world"}


def test_get_data_source_factory_routes_by_backend(tmp_path):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"utterance_id": ["a"], "utterance_text": ["hi there"]}).to_csv(csv_path, index=False)
    cfg = DataSourceCfg(backend="local_file", local_file=LocalFileSourceCfg(path=str(csv_path)))
    source = get_data_source(cfg)
    assert isinstance(source, LocalFileDataSource)


def test_get_data_source_unknown_backend_raises():
    cfg = DataSourceCfg.model_construct(backend="not_a_real_backend")
    with pytest.raises(ValueError):
        get_data_source(cfg)
