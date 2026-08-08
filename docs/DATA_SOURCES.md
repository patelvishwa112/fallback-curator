# Data sources

Every backend implements the same contract: return a DataFrame with five
standard columns. Nothing downstream of `load_utterances()` cares which
backend produced it.

```
utterance_id     unique identifier (required)
utterance_text   the raw fallback utterance (required)
session_id       optional
message_id       optional
event_date       optional
```

Your source table almost certainly uses different column names — every
backend takes a `column_map` to translate:

```yaml
column_map:
  utterance_id: message_uuid       # -> your column name
  utterance_text: raw_text
  session_id: conversation_id
  message_id: null                  # you don't have this column -- fine, it'll be filled with None
  event_date: created_at
```

---

## Local file (the default)

```yaml
data_source:
  backend: local_file
  local_file:
    path: "./my_export.csv"    # or .parquet / .jsonl
    format: auto                # auto-detects from extension, or set csv|parquet|jsonl explicitly
    column_map: { ... }
```

Zero setup, works offline. This is what the bundled sample dataset uses.
Good for a first export, a quick experiment, or genuinely small corpora.

---

## SQLite

```yaml
data_source:
  backend: sqlite
  sqlite:
    db_path: "./fallback_logs.db"
    table: "utterances"
    where: "event_date >= '2024-01-01'"    # optional, appended as-is to the WHERE clause
    column_map: { ... }
```

---

## BigQuery

```yaml
data_source:
  backend: bigquery
  bigquery:
    project: "my-gcp-project"
    dataset: "chatbot_logs"
    table: "fallback_utterances"
    lookback_days: 730             # spec's "two years" window -- partition-pruned, see below
    extra_where: "channel = 'web'" # optional additional filter, ANDed with the date window
    limit: null                    # optional row cap
    credentials_path: null         # null = use Application Default Credentials
    column_map: { ... }
```

```bash
pip install -e ".[bigquery]"   # from a clone; or add `@ git+https://github.com/patelvishwa112/fallback-curator.git` if installing standalone
gcloud auth application-default login   # one-time, or set credentials_path / GOOGLE_APPLICATION_CREDENTIALS
```

**What query it actually runs** (spec §40's own strategy — constrain the
date window first so BigQuery prunes partitions instead of scanning the
whole table):

```sql
SELECT message_uuid AS utterance_id, raw_text AS utterance_text,
       conversation_id AS session_id, created_at AS event_date
FROM `my-gcp-project.chatbot_logs.fallback_utterances`
WHERE created_at >= DATE_SUB(CURRENT_DATE(), INTERVAL 730 DAY)
  AND (channel = 'web')
```

Call `.query_preview()` on the source object to see the exact SQL before
running it against real data:

```python
from fallback_curator.data.bigquery_source import BigQueryDataSource
from fallback_curator.config import BigQuerySourceCfg

cfg = BigQuerySourceCfg(project="my-gcp-project", dataset="chatbot_logs", table="fallback_utterances")
print(BigQueryDataSource(cfg).query_preview())
```

> **Honesty note:** this adapter is implemented against the documented
> `google-cloud-bigquery` client API and follows the spec's own query
> pattern, but was not validated against a real BigQuery project during
> this package's development (no BigQuery access was available in that
> environment — see [JOURNEY.md](JOURNEY.md)). Sanity-check
> `.query_preview()`'s output against your actual schema, and run a
> `limit`-capped test query first, before pointing this at a production
> table.

For partition pruning to actually work, your source table should be
partitioned on the column you map to `event_date` — see
[BigQuery's partitioned tables docs](https://cloud.google.com/bigquery/docs/partitioned-tables)
if it isn't yet.

---

## Any other SQL database (Postgres, MySQL, Snowflake, Redshift, SQL Server, ...)

```yaml
data_source:
  backend: sqlalchemy
  sqlalchemy:
    connection_string_env: "FALLBACK_CURATOR_DB_URL"   # env var NAME, not the string itself
    table: "utterances"
    where: "event_date >= '2024-01-01'"
    limit: null
    column_map: { ... }
```

```bash
pip install -e ".[sql]"   # from a clone; or add `@ git+https://github.com/patelvishwa112/fallback-curator.git` if installing standalone
pip install psycopg2-binary          # + whatever driver your database needs -- SQLAlchemy doesn't bundle drivers
export FALLBACK_CURATOR_DB_URL="postgresql://user:pass@host:5432/db"
```

One interface, dozens of backends via their SQLAlchemy dialect + driver:

| Database | Driver package |
|---|---|
| Postgres | `psycopg2-binary` |
| MySQL/MariaDB | `pymysql` |
| Snowflake | `snowflake-sqlalchemy` |
| SQL Server | `pyodbc` |
| Redshift | `sqlalchemy-redshift` + `psycopg2-binary` |

The connection string is read from an **environment variable**
(`connection_string_env` names it), never written into the YAML — so
credentials never end up committed alongside a config file.

---

## Writing your own adapter

For anything not covered above — Elasticsearch, MongoDB, a REST API, a
Kafka topic export, a proprietary log format — implement one method:

```python
from fallback_curator.data.base import DataSource, apply_column_map, clean_utterances
import pandas as pd

class MyElasticsearchSource:
    def __init__(self, index: str, es_client):
        self.index = index
        self.es = es_client

    def load_utterances(self) -> pd.DataFrame:
        hits = self.es.search(index=self.index, size=10000)["hits"]["hits"]
        df = pd.DataFrame([h["_source"] for h in hits])
        df = df.rename(columns={"id": "utterance_id", "text": "utterance_text"})
        return clean_utterances(df)   # drops null/empty rows -- do this in every adapter
```

That's the entire contract — `DataSource` is a `typing.Protocol`, so you
don't need to inherit from anything, just match the shape. Use it
directly:

```python
from fallback_curator import load_pipeline_config, build_index
from fallback_curator.pipeline.normalize import prepare_corpus_frame

cfg = load_pipeline_config("balanced")
source = MyElasticsearchSource(index="fallback-logs", es_client=my_client)
raw = source.load_utterances()
corpus, n_dropped = prepare_corpus_frame(raw)
index = build_index(corpus, cfg)
```

(`load_and_prepare_corpus()` is a convenience wrapper around
`get_data_source(config.data_source)` for the built-in backends; for a
custom adapter, call `prepare_corpus_frame` directly as shown above
instead of going through the config-driven factory.)

## Sampling for fast iteration

Every backend's output goes through the same optional subsampling step
before normalization — the whole point of this project is not needing
to run the expensive stages over your full corpus while you're still
tuning:

```yaml
data_source:
  sample_size: 20000    # null = use everything
  sample_seed: 42
```

If you already know a set of utterance_ids you want guaranteed to stay in
the sample (e.g. your own eval ground truth), pass `preserve_ids` to
`load_and_prepare_corpus()` directly:

```python
corpus, stats = load_and_prepare_corpus(cfg, preserve_ids={"id1", "id2", ...})
```
