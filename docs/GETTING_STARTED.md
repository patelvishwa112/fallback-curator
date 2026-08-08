# Getting started

## Install

Not on PyPI yet. The example query profiles used throughout this guide
live in the repo itself (not inside the installed package), so clone
rather than `pip install` a bare dependency:

```bash
git clone https://github.com/patelvishwa112/fallback-curator.git
cd fallback-curator
python -m venv .venv && source .venv/bin/activate   # or your preferred env manager
pip install -e ".[embeddings,ui]"
```

Extras are opt-in (see the table in [README.md](../README.md#install)).
If you only want to experiment with the lexical stages first (no ML
model download, fastest possible iteration), the base install
(`pip install -e .`) works standalone — set `semantic.enabled: false` in
your config and everything still runs end to end.

Just want the library in an existing project, no repo clone? `pip install
"fallback-curator[embeddings,ui] @ git+https://github.com/patelvishwa112/fallback-curator.git"`
works too — you'll write your own `QueryProfile` in Python instead of
copying the bundled example YAMLs (see the README's Quickstart section).

## 60-second quickstart

Nothing to configure yet — this uses the bundled synthetic sample dataset
(`fallback_curator/sample_data/sample_utterances.csv`, ~150 fictional
"financial company" fallback utterances):

```bash
fallback-curator doctor
fallback-curator run --profile examples/configs/account_closure.yaml
```

You should see a funnel (corpus → candidates → curated) and a short list
of on-topic utterances with scores. Try the interactive UI next:

```bash
fallback-curator serve
# open http://127.0.0.1:8420
```

Pick "account closure" (or another topic) from the "Quick start" dropdown
on the left, click **Run curation**, and watch the funnel/clusters/
results panels populate.

## Your first real query

Copy an example config and edit it:

```bash
cp examples/configs/account_closure.yaml my_query.yaml
```

```yaml
topic: "your topic here"
description: "One sentence: what does the customer want?"
positive_examples:
  - "A real (or realistic) phrasing of the request"
negative_examples:
  - "A phrasing that LOOKS similar but means something different"
keywords: ["a", "few", "important", "terms"]
max_examples: 50
```

Only `topic` is strictly required, but `description` + a couple of
`positive_examples` make a real difference to result quality — see
[CONFIGURATION.md](CONFIGURATION.md#query-profile-analyst-input) for the
full field reference and spec §7-8's reasoning for why each field exists.

```bash
fallback-curator run --profile my_query.yaml
```

## Connecting your own data

By default `data_source.backend` is `local_file`, pointed at the bundled
sample CSV. To use your own data, write a config with a different
`data_source` block. See [DATA_SOURCES.md](DATA_SOURCES.md) for
local files / SQLite / BigQuery / any SQL database / a fully custom
adapter, with worked examples for each.

```bash
fallback-curator init-config --preset balanced --output my_config.yaml
# edit my_config.yaml's data_source: section
fallback-curator run --profile my_query.yaml --config my_config.yaml
```

## Adding semantic + LLM stages

Both are optional and off by default in terms of hard requirements (the
`semantic.enabled` flag defaults to `true` in the shipped presets, but
gracefully needs the `embeddings` extra installed; `verification.enabled`
defaults to `false`, i.e. genuinely opt-in). See
[MODELS.md](MODELS.md) for swapping in your own embedding model or LLM
endpoint.

```bash
pip install -e ".[embeddings]"     # local sentence-transformers/transformers models
pip install -e ".[llm]"            # any OpenAI-compatible endpoint for verification
export OPENAI_API_KEY=sk-...       # only if models.llm.base_url points at a hosted provider
```

## Project layout

```
fallback_curator/
├── config.py            QueryProfile + PipelineConfig (pydantic) + presets
├── cli.py                typer CLI: doctor / run / init-config / serve
├── corpus.py              load_and_prepare_corpus() + build_index() convenience wrappers
├── store.py                SQLite persistence for interactive runs
├── data/                   DataSource implementations (local file, SQLite, BigQuery, SQLAlchemy)
├── embeddings/              EmbeddingProvider implementations (sentence-transformers, transformers)
├── llm/                     OpenAI-compatible LLM client
├── pipeline/                the 12 pipeline stages + orchestrator
├── eval/                    metrics + generic evaluation harness
├── ui/                      FastAPI backend + static vanilla-JS frontend
├── prompts/                  verification prompt template
├── configs/                  bundled balanced/precision/discovery presets
└── sample_data/               bundled quickstart dataset

examples/          example QueryProfile YAMLs + an eval-harness demo script
docs/               this file, CONFIGURATION.md, MODELS.md, DATA_SOURCES.md, JOURNEY.md
tests/               pytest suite -- fast by default (mocked providers); one
                     real-model integration test, skipped unless [embeddings] is installed
```

## Running the test suite yourself

```bash
pip install -e ".[dev,ui,llm,sql]"
pytest -q                       # fast: ~3s, no model downloads
pip install -e ".[embeddings]"
pytest -q -m integration        # adds one real (tiny) embedding-model smoke test
```

## Troubleshooting

- **`fallback-curator doctor` reports a missing backend** — install the
  matching extra (the error message names it directly).
- **Verification raises about a missing API key** — `models.llm.base_url`
  looks like a hosted provider (OpenAI/Azure) but the environment
  variable named in `models.llm.api_key_env` isn't set. Local servers
  (Ollama, vLLM, LM Studio) usually don't need a real key.
- **Clustering silently produces one cluster per candidate** — either
  `clustering.algorithm: none`, or the `clustering` extra (hdbscan) isn't
  installed and the pipeline fell back gracefully (`doctor` will flag
  this). Diversity selection still works in this mode, just without
  cluster-aware grouping — see [CONFIGURATION.md](CONFIGURATION.md).
- **Results look empty / precision looks low for one specific topic** —
  see [JOURNEY.md](JOURNEY.md)'s findings on threshold calibration; try
  the `discovery` preset first to check whether relevant content exists
  in the pool at all before tightening.
