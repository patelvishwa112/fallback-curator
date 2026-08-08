"""BigQuery as the historical-utterance source -- the data platform the
original spec assumes (spec §40-41: partition the source table by
`event_date`, constrain the two-year search window, let cheap retrieval
do the heavy filtering rather than asking BigQuery to fuzzy-match
millions of rows per analyst query).

Requires the `bigquery` extra: `pip install fallback-curator[bigquery]`.
Authenticates via Application Default Credentials by default (run
`gcloud auth application-default login` once, or set
`GOOGLE_APPLICATION_CREDENTIALS`), or point `credentials_path` at a
service-account JSON key file explicitly.

NOTE: this adapter is implemented against the documented BigQuery Python
client API and follows spec §40's own query pattern, but has not been
exercised against a real BigQuery project in this repo's own validation
(no BigQuery access was available) -- see docs/DATA_SOURCES.md for the
exact query it runs and how to sanity-check it against your schema before
trusting it on a real workload.
"""
from __future__ import annotations

import pandas as pd

from fallback_curator.config import BigQuerySourceCfg
from fallback_curator.data.base import apply_column_map, clean_utterances


class BigQueryDataSource:
    def __init__(self, cfg: BigQuerySourceCfg):
        self.cfg = cfg

    def _build_query(self) -> str:
        cm = self.cfg.column_map
        select_cols = [f"{cm.utterance_id} AS utterance_id", f"{cm.utterance_text} AS utterance_text"]
        if cm.session_id:
            select_cols.append(f"{cm.session_id} AS session_id")
        if cm.message_id:
            select_cols.append(f"{cm.message_id} AS message_id")
        if cm.event_date:
            select_cols.append(f"{cm.event_date} AS event_date")

        table = f"`{self.cfg.project}.{self.cfg.dataset}.{self.cfg.table}`"
        where_clauses = []
        if cm.event_date:
            # Partition pruning: constrain to the lookback window BEFORE any
            # other filtering, so BigQuery only scans the relevant date
            # partitions instead of the full two-year table (spec §40).
            where_clauses.append(
                f"{cm.event_date} >= DATE_SUB(CURRENT_DATE(), INTERVAL {self.cfg.lookback_days} DAY)"
            )
        if self.cfg.extra_where:
            where_clauses.append(f"({self.cfg.extra_where})")
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = f"LIMIT {self.cfg.limit}" if self.cfg.limit else ""

        return f"SELECT {', '.join(select_cols)}\nFROM {table}\n{where_sql}\n{limit_sql}".strip()

    def query_preview(self) -> str:
        """Returns the exact SQL this source would run, without running
        it -- use this to sanity-check against your schema/permissions
        before pointing it at a real project (see docs/DATA_SOURCES.md)."""
        return self._build_query()

    def load_utterances(self) -> pd.DataFrame:
        try:
            from google.cloud import bigquery
        except ImportError as e:
            raise ImportError(
                "google-cloud-bigquery is required for data_source.backend='bigquery'. "
                "Install with: pip install fallback-curator[bigquery]"
            ) from e

        if not (self.cfg.project and self.cfg.dataset and self.cfg.table):
            raise ValueError(
                "data_source.bigquery.project/dataset/table are all required when backend=bigquery"
            )

        client_kwargs = {"project": self.cfg.project}
        if self.cfg.credentials_path:
            from google.oauth2 import service_account

            client_kwargs["credentials"] = service_account.Credentials.from_service_account_file(
                self.cfg.credentials_path
            )
        client = bigquery.Client(**client_kwargs)

        query = self._build_query()
        df = client.query(query).to_dataframe()

        df = apply_column_map(df, self.cfg.column_map)
        return clean_utterances(df)
