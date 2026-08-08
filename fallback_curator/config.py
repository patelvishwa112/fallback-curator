"""Config schema for fallback-curator.

Two things are configured separately, on purpose:

- **`models:`** -- HOW to talk to an embedding model and an LLM. Provider
  setup: which backend, which model name, auth, and free-form kwargs
  passed straight through to the underlying library/API. Swapping a model
  should never require touching pipeline logic, only this section.
- **Pipeline stage sections** (`retrieval:`, `semantic:`, `hybrid:`,
  `dedup:`, `clustering:`, `selection:`, `verification:`) -- HOW to use
  whatever the models above return: thresholds, weights, budget caps.

`data_source:` configures where historical utterances come from (a local
file by default; SQLite/BigQuery/any-SQLAlchemy-supported-database as
drop-in alternatives -- see docs/DATA_SOURCES.md).

Load with `load_pipeline_config(path_or_preset)`. Three ready-made
presets ship in `fallback_curator/configs/`: `balanced` (default),
`precision`, `discovery` -- see docs/CONFIGURATION.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PACKAGE_ROOT = Path(__file__).resolve().parent
PRESET_DIR = PACKAGE_ROOT / "configs"
SAMPLE_DATA_DIR = PACKAGE_ROOT / "sample_data"


def resolve_path(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path.cwd() / p


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Analyst input -> Query Profile (spec §7-8)
# --------------------------------------------------------------------------


class QueryProfile(Model):
    """The structured internal representation of analyst input (spec §8)."""

    topic: str
    description: str = ""
    intent: str = ""
    synthetic_examples: list[str] = Field(default_factory=list)
    positive_examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    exclusion_keywords: list[str] = Field(default_factory=list)
    regex: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    max_examples: int = 200

    def all_query_texts(self) -> list[str]:
        """Every free-text seed the analyst gave us, in priority order."""
        out = [t for t in (self.topic, self.intent, self.description) if t]
        out += list(self.synthetic_examples)
        out += list(self.positive_examples)
        return out

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------
# models: -- provider setup (embedding model + LLM)
# --------------------------------------------------------------------------


class EmbeddingModelCfg(Model):
    """How to embed text. Two backends:

    - `sentence_transformers` (default): easiest for the ~thousand models
      published in that format (BGE, GTE, E5, jina, MiniLM, ...).
    - `transformers`: raw HF `AutoModel` + manual pooling, for models with
      no sentence-transformers wrapper, or when you need full control.

    `model_kwargs`/`encode_kwargs`/`tokenizer_kwargs` are passed straight
    through, unvalidated, to the underlying library -- e.g.
    `model_kwargs: {torch_dtype: float16}`, `encode_kwargs: {prompt_name:
    query}` for models with task-specific prompts (jina, e5-instruct).
    See docs/MODELS.md.
    """

    backend: Literal["sentence_transformers", "transformers"] = "sentence_transformers"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str | None = None  # None = auto-detect cuda > mps > cpu
    trust_remote_code: bool = False
    batch_size: int = 64
    normalize: bool = True
    max_length: int | None = None
    pooling: Literal["mean", "cls"] = "mean"  # transformers backend only
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    encode_kwargs: dict[str, Any] = Field(default_factory=dict)
    tokenizer_kwargs: dict[str, Any] = Field(default_factory=dict)


class LlmModelCfg(Model):
    """Any OpenAI-compatible chat-completions endpoint: OpenAI, Azure
    OpenAI, Ollama, vLLM, LM Studio, oMLX-serve, together.ai, Groq, a
    company-internal gateway, ... anything speaking the same wire format.

    `api_key_env` names an ENVIRONMENT VARIABLE to read the key from --
    never put a real key in a YAML file (config files get committed).
    `extra_body` passes provider-specific sampling params the standard
    OpenAI API doesn't define, e.g. `top_k` (supported by Ollama/vLLM's
    OpenAI-compat layers, not by OpenAI itself) -- see docs/MODELS.md.
    """

    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 120
    stop: list[str] | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ModelsCfg(Model):
    embedding: EmbeddingModelCfg = EmbeddingModelCfg()
    llm: LlmModelCfg = LlmModelCfg()


# --------------------------------------------------------------------------
# data_source: -- where historical utterances come from
# --------------------------------------------------------------------------


class ColumnMap(Model):
    """Maps YOUR source table's column names onto the pipeline's standard
    schema. Only utterance_id and utterance_text are required; the rest
    are optional and filled with None if absent."""

    utterance_id: str = "utterance_id"
    utterance_text: str = "utterance_text"
    session_id: str | None = "session_id"
    message_id: str | None = "message_id"
    event_date: str | None = "event_date"


class LocalFileSourceCfg(Model):
    path: str = str(SAMPLE_DATA_DIR / "sample_utterances.csv")
    format: Literal["auto", "csv", "parquet", "jsonl"] = "auto"
    column_map: ColumnMap = ColumnMap()


class SqliteSourceCfg(Model):
    db_path: str = ""
    table: str = "utterances"
    column_map: ColumnMap = ColumnMap()
    where: str | None = None


class BigQuerySourceCfg(Model):
    project: str = ""
    dataset: str = ""
    table: str = ""
    column_map: ColumnMap = ColumnMap()
    lookback_days: int = 730
    extra_where: str | None = None
    credentials_path: str | None = None
    limit: int | None = None


class SqlAlchemySourceCfg(Model):
    """Generic RDBMS access (Postgres, MySQL, Snowflake, SQL Server,
    Redshift, ...) through one driver-agnostic interface. `connection_string`
    should reference credentials via env vars, e.g.
    `postgresql://user:${DB_PASSWORD}@host/db` -- see docs/DATA_SOURCES.md."""

    connection_string_env: str = "FALLBACK_CURATOR_DB_URL"
    table: str = "utterances"
    column_map: ColumnMap = ColumnMap()
    where: str | None = None
    limit: int | None = None


class DataSourceCfg(Model):
    backend: Literal["local_file", "sqlite", "bigquery", "sqlalchemy"] = "local_file"
    local_file: LocalFileSourceCfg = LocalFileSourceCfg()
    sqlite: SqliteSourceCfg = SqliteSourceCfg()
    bigquery: BigQuerySourceCfg = BigQuerySourceCfg()
    sqlalchemy: SqlAlchemySourceCfg = SqlAlchemySourceCfg()
    sample_size: int | None = None  # cap corpus size for fast iteration; None = use everything
    sample_seed: int = 42


# --------------------------------------------------------------------------
# Pipeline stage tuning (spec §35-36)
# --------------------------------------------------------------------------


class RetrievalCfg(Model):
    keyword_enabled: bool = True
    ngram_enabled: bool = True
    ngram_sizes: list[int] = Field(default_factory=lambda: [2, 3])
    tfidf_enabled: bool = True
    bm25_enabled: bool = True
    fuzzy_enabled: bool = True
    phrase_matching_enabled: bool = True
    fuzzy_score_cutoff: float = 78.0  # rapidfuzz 0-100 scale
    tfidf_top_k: int = 5000
    bm25_top_k: int = 5000
    fuzzy_top_k: int = 2000
    keyword_top_k: int = 5000
    weight_lexical: float = 0.40
    weight_phrase: float = 0.25
    weight_keyword_coverage: float = 0.20
    weight_fuzzy: float = 0.15
    short_utterance_token_threshold: int = 3
    short_utterance_lexical_boost: float = 0.25
    reduction_strategy: Literal["top_k", "percentile", "threshold"] = "top_k"
    candidate_cap: int = 8000
    candidate_percentile: float = 99.0
    candidate_score_threshold: float = 0.05


class SemanticCfg(Model):
    enabled: bool = True
    semantic_top_k: int = 2000
    similarity_threshold: float = 0.15  # absolute sanity backstop, not the primary gate -- see below
    use_percentile_reduction: bool = True
    semantic_top_percentile: float = 80.0  # keep top (100-80)=20% of THIS query's own pool
    prototype_aggregation: Literal["max", "weighted_topk"] = "weighted_topk"
    prototype_topk: int = 3
    use_contrastive: bool = True
    contrastive_weight: float = 0.35


class HybridCfg(Model):
    weight_lexical: float = 0.25
    weight_semantic: float = 0.55
    weight_phrase: float = 0.10
    weight_coverage: float = 0.10


class DedupCfg(Model):
    near_dup_cosine_threshold: float = 0.965
    near_dup_token_jaccard_threshold: float = 0.90


class ClusteringCfg(Model):
    algorithm: Literal["hdbscan", "none"] = "hdbscan"
    min_cluster_size: int = 5
    min_samples: int = 3
    use_umap: bool = False
    umap_min_candidates: int = 500
    umap_n_neighbors: int = 15
    umap_n_components: int = 10


class SelectionCfg(Model):
    max_examples: int = 200  # overridden by QueryProfile.max_examples at run time
    cohesion_weight: float = 0.65
    diversity_weight: float = 0.35
    redundancy_threshold: float = 0.90
    per_cluster_cap_fraction: float = 0.35
    min_cohesion_floor: float = 0.40
    min_lexical_corroboration: float = 0.05
    semantic_only_confidence_bar: float = 0.65


class VerificationCfg(Model):
    enabled: bool = False  # opt-in: the one deliberately expensive stage
    max_candidates: int = 60
    confidence_threshold: float = 0.70
    shortlist_multiplier: float = 2.5


class PipelineConfig(Model):
    profile: str = "balanced"
    seed: int = 42
    models: ModelsCfg = ModelsCfg()
    data_source: DataSourceCfg = DataSourceCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    semantic: SemanticCfg = SemanticCfg()
    hybrid: HybridCfg = HybridCfg()
    dedup: DedupCfg = DedupCfg()
    clustering: ClusteringCfg = ClusteringCfg()
    selection: SelectionCfg = SelectionCfg()
    verification: VerificationCfg = VerificationCfg()

    def hash(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_pipeline_config(preset: str | Path = "balanced") -> PipelineConfig:
    """Load a named preset (`balanced` | `precision` | `discovery`) or a
    path to a YAML file that overlays `balanced`."""
    base = yaml.safe_load((PRESET_DIR / "base.yaml").read_text())
    preset_path = PRESET_DIR / f"profile_{preset}.yaml"
    if preset != "balanced" and preset_path.exists():
        overlay = yaml.safe_load(preset_path.read_text()) or {}
        merged = _deep_merge(base, overlay)
    elif Path(preset).exists():
        overlay = yaml.safe_load(Path(preset).read_text()) or {}
        merged = _deep_merge(base, overlay)
    else:
        merged = base
    return PipelineConfig.model_validate(merged)


def load_query_profile(path: str | Path) -> QueryProfile:
    data = yaml.safe_load(Path(path).read_text())
    return QueryProfile.model_validate(data)
