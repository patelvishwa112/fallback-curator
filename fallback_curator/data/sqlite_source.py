"""A local SQLite database as the historical-utterance source -- handy if
you've already exported fallback logs into a local DB, or for a bigger-
than-CSV local dataset without standing up a server."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from fallback_curator.config import SqliteSourceCfg
from fallback_curator.data.base import apply_column_map, clean_utterances


class SQLiteDataSource:
    def __init__(self, cfg: SqliteSourceCfg):
        self.cfg = cfg

    def load_utterances(self) -> pd.DataFrame:
        if not self.cfg.db_path:
            raise ValueError("data_source.sqlite.db_path is required when backend=sqlite")
        db_path = Path(self.cfg.db_path)
        if not db_path.exists():
            raise FileNotFoundError(f"data_source.sqlite.db_path={str(db_path)!r} does not exist.")

        query = f"SELECT * FROM {self.cfg.table}"
        if self.cfg.where:
            query += f" WHERE {self.cfg.where}"

        with sqlite3.connect(str(db_path)) as conn:
            df = pd.read_sql_query(query, conn)

        df = apply_column_map(df, self.cfg.column_map)
        return clean_utterances(df)
