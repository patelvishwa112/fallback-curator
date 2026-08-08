"""Generic RDBMS access via SQLAlchemy -- the "any other database" bridge.
One interface, dozens of supported backends through their respective
SQLAlchemy dialects: Postgres, MySQL/MariaDB, Snowflake, Redshift, SQL
Server, Oracle, even BigQuery (via `sqlalchemy-bigquery`, if you'd rather
use a connection string than the dedicated `bigquery` backend).

Requires the `sql` extra (`pip install fallback-curator[sql]`) PLUS
whichever DBAPI driver your database needs (e.g. `psycopg2-binary` for
Postgres, `snowflake-sqlalchemy` for Snowflake) -- SQLAlchemy doesn't
bundle drivers itself.

The connection string is read from an ENVIRONMENT VARIABLE
(`sqlalchemy.connection_string_env`), never written into the config file,
so credentials never end up committed alongside a YAML config.
"""
from __future__ import annotations

import os

import pandas as pd

from fallback_curator.config import SqlAlchemySourceCfg
from fallback_curator.data.base import apply_column_map, clean_utterances


class SqlAlchemyDataSource:
    def __init__(self, cfg: SqlAlchemySourceCfg):
        self.cfg = cfg

    def load_utterances(self) -> pd.DataFrame:
        try:
            import sqlalchemy
        except ImportError as e:
            raise ImportError(
                "sqlalchemy is required for data_source.backend='sqlalchemy'. "
                "Install with: pip install fallback-curator[sql] plus your database's driver "
                "(e.g. psycopg2-binary for Postgres)."
            ) from e

        connection_string = os.environ.get(self.cfg.connection_string_env)
        if not connection_string:
            raise ValueError(
                f"Environment variable {self.cfg.connection_string_env!r} "
                "(data_source.sqlalchemy.connection_string_env) is not set. Example: "
                f'export {self.cfg.connection_string_env}="postgresql://user:pass@host:5432/db"'
            )

        engine = sqlalchemy.create_engine(connection_string)
        query = f"SELECT * FROM {self.cfg.table}"
        if self.cfg.where:
            query += f" WHERE {self.cfg.where}"
        if self.cfg.limit:
            query += f" LIMIT {self.cfg.limit}"

        with engine.connect() as conn:
            df = pd.read_sql_query(sqlalchemy.text(query), conn)

        df = apply_column_map(df, self.cfg.column_map)
        return clean_utterances(df)
