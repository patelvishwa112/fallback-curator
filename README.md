# fallback-curator

[![tests](https://github.com/patelvishwa112/fallback-curator/actions/workflows/test.yml/badge.svg)](https://github.com/patelvishwa112/fallback-curator/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

Mine historical chatbot fallback utterances into a bounded, diverse,
high-precision curated dataset — without precomputed embeddings.

Give it a topic ("savings account closure"), a description, and a couple
of example phrasings. It searches your historical fallback log and hands
back a curated, deduplicated, diverse set of real utterances that belong
to that topic — with a full evidence trail for every one it picked.

```
"How do I close my savings account?"
        │
        ▼
   cheap lexical retrieval (BM25/TF-IDF/keyword/fuzzy)  ← runs over the WHOLE corpus
        │  120,000 utterances → 800 candidates
        ▼
   embeddings, generated ONLY for those 800              ← the expensive step, minimized
        │  800 → 140 semantically relevant
        ▼
   clustering + diversity-aware selection
        │  140 → 25 curated examples, spanning subtopics
        ▼
   optional LLM verification (any OpenAI-compatible endpoint)
        │
        ▼
   curated dataset + why each example was picked
```

## Why this exists

Most utterance-curation approaches assume you already have an embedding
index over your whole historical corpus. If you don't — and building one
over millions of rows before you know the approach is useful is expensive
— you need a different starting point: **cheap text retrieval shrinks the
search space first, and embeddings only get computed for what's left.**
That's the entire design of this package. See
[docs/JOURNEY.md](docs/JOURNEY.md) for the full story of how this
architecture was validated, including real bugs found and fixed along the
way, written for readers who aren't already deep in IR/ML terminology.

## Install

Not on PyPI yet — install straight from GitHub:

```bash
pip install "fallback-curator[embeddings,ui] @ git+https://github.com/patelvishwa112/fallback-curator.git"
```

Extras are opt-in so the base install stays light:

| Extra | Adds | Needed for |
|---|---|---|
| `embeddings` | sentence-transformers, transformers, torch | the semantic stage (Stage 5-7) |
| `clustering` | hdbscan, umap-learn | subtopic discovery + diversity (Stage 9) |
| `llm` | openai | optional verification against any OpenAI-compatible endpoint (Stage 12) |
| `bigquery` | google-cloud-bigquery | BigQuery as your data source |
| `sql` | sqlalchemy | Postgres/MySQL/Snowflake/etc as your data source |
| `ui` | fastapi, uvicorn | the interactive local dashboard |
| `all` | everything above | the full experience |

Lexical-only mode (no `embeddings` extra) still works end to end — it's
the fast, dependency-light path for iterating on retrieval before paying
for embeddings at all (see [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).

## Quickstart

The example query profiles and configs referenced below live in the repo,
not in the installed package, so the fastest way to see it work end to end
is to clone rather than `pip install` a bare library dependency:

```bash
git clone https://github.com/patelvishwa112/fallback-curator.git
cd fallback-curator
pip install -e ".[embeddings,clustering,ui]"

fallback-curator doctor
fallback-curator run --profile examples/configs/account_closure.yaml
fallback-curator serve   # interactive UI at http://127.0.0.1:8420
```

No data setup, no API keys — `doctor` and `run` both work immediately
against the bundled synthetic sample dataset.

Using it as a library instead? The bundled sample dataset ships inside the
package either way, but a `QueryProfile` for your own topic is just a few
fields you construct in Python — no repo clone needed:

```python
from fallback_curator import (
    load_pipeline_config, load_and_prepare_corpus, build_index,
    run_curation, QueryProfile,
)

cfg = load_pipeline_config("balanced")               # or "precision" / "discovery", or your own YAML
corpus, stats = load_and_prepare_corpus(cfg)          # bundled sample data by default
index = build_index(corpus, cfg)                      # build the lexical index ONCE, reuse across queries

profile = QueryProfile(
    topic="savings account closure",
    description="Customer wants information about closing their savings account.",
    positive_examples=["How do I close my savings account?"],
    negative_examples=["Why was my account closed?"],
    max_examples=25,
)
result = run_curation(index, profile, cfg)
print(result.curated[["utterance_text", "cohesion_score", "final_score", "acceptance_reason"]])
```

## Point it at your own data

Nothing above is specific to the bundled sample dataset. Swap the data
source in your config:

```yaml
data_source:
  backend: bigquery   # or: local_file | sqlite | sqlalchemy
  bigquery:
    project: "my-gcp-project"
    dataset: "chatbot_logs"
    table: "fallback_utterances"
    lookback_days: 730
    column_map:
      utterance_id: message_uuid
      utterance_text: raw_text
      event_date: created_at
```

Have a Postgres/Snowflake/MySQL table instead? `backend: sqlalchemy` works
the same way through one driver-agnostic connection string. Something else
entirely (Elasticsearch, a REST API, a Kafka export)? Implement one method
returning a DataFrame with five columns and you're done — see
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Swap models freely

**Embeddings** — any sentence-transformers or raw transformers model, with your own kwargs:

```yaml
models:
  embedding:
    backend: sentence_transformers        # or: transformers
    model: "BAAI/bge-small-en-v1.5"       # any HF model id
    device: cuda
    encode_kwargs:
      prompt_name: query                  # model-specific kwargs pass straight through
```

**LLM verification** — any OpenAI-compatible endpoint: OpenAI, Azure OpenAI, Ollama, vLLM, LM Studio, oMLX-serve, Groq, together.ai, your company's internal gateway:

```yaml
models:
  llm:
    base_url: "http://localhost:11434/v1"  # Ollama, running locally
    api_key_env: "OLLAMA_KEY"              # env var name -- never a literal key in the config
    model: "llama3.1"
    temperature: 0.0
    max_tokens: 120
    stop: ["\n\n"]
    extra_body:
      top_k: 40                            # provider-specific params (not in the OpenAI spec) go here
```

Full reference for every field: [docs/MODELS.md](docs/MODELS.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Configuration presets

| Preset | Use when | Behavior |
|---|---|---|
| `precision` | you want a very clean dataset | high cohesion floor, verification on by default, may return fewer than `max_examples` rather than pad with weak matches |
| `balanced` (default) | general use | moderate thresholds and diversity |
| `discovery` | exploring new content opportunities | high recall, high diversity weight, verification off |

## Evaluating retrieval quality

If you have (or can build) a small labeled ground truth, the eval harness
measures Recall@K/Precision@K/diversity for your config against cheaper
baselines (keyword-only, BM25/TF-IDF-only, lexical-only) — see
[examples/run_eval_demo.py](examples/run_eval_demo.py) and
`fallback_curator.eval`.

## Docs

- [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) — install, first run, project layout
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — every config field, what it does, defaults
- [docs/MODELS.md](docs/MODELS.md) — swapping embedding models and LLM providers
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) — BigQuery, SQL, local files, and writing your own adapter
- [docs/JOURNEY.md](docs/JOURNEY.md) — the full story: spec → experiments → real bugs found → glossary, written to be readable without an ML background

## License

MIT — see [LICENSE](LICENSE).
