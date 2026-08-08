# Configuration reference

Two YAML files drive every run: a **QueryProfile** (what you're looking
for — changes every run) and a **PipelineConfig** (how the pipeline
should behave — changes rarely, usually just picking a preset). This
document covers both, field by field.

Load a preset with `load_pipeline_config("balanced" | "precision" |
"discovery")`, or write your own YAML (it overlays `balanced`, so you
only need to list what you're changing) and pass its path instead.

```bash
fallback-curator init-config --preset balanced --output my_config.yaml
```

---

## Query Profile (analyst input)

```yaml
topic: "Close savings account"
description: "Customer wants information about closing their savings account."
intent: ""                          # alternative/additional framing to description
synthetic_examples: []               # hypothetical phrasings you imagine a user typing
positive_examples:
  - "How do I close my savings account?"
negative_examples:
  - "Why was my account closed?"     # superficially similar, semantically different
keywords: ["close", "closure", "cancel", "terminate"]
exclusion_keywords: []               # hard-drop any candidate containing these
regex: []                            # analyst-authored regex patterns, ORed into keyword matching
entities: []                         # domain nouns, folded in with keywords
max_examples: 200
```

| Field | Required? | What it does |
|---|---|---|
| `topic` | **yes** (or description/intent/an example) | Short label; also a semantic prototype and a lexical query source. |
| `description` | recommended | The clearest statement of what content this is about. Strongest semantic signal. |
| `intent` | optional | Alternative to `description` if you think in intent-classifier terms. |
| `synthetic_examples` | optional | Phrasings YOU imagine — useful when you don't have real historical examples yet. |
| `positive_examples` | recommended | Real (or realistic) utterances you already know belong. Each becomes its own semantic prototype (spec §20 — one embedding rarely captures a whole intent). |
| `negative_examples` | recommended for confusable topics | Utterances that look similar but mean something different. Used for contrastive scoring (spec §46-47) — the single highest-leverage field for separating "account closure" from "why was my account closed." |
| `keywords` | recommended for short/jargon-heavy topics | High-precision terms (spec §45) — matters most for utterances with almost no semantic context ("APR", "fees"). |
| `exclusion_keywords` | optional | Hard veto — any candidate containing one of these is dropped regardless of score. |
| `regex` | optional | Escape hatch for patterns keywords can't express. |
| `max_examples` | optional (default 200) | The budget. The pipeline may return FEWER than this (especially under the `precision` preset) — it never pads with weak matches to hit the number. |

---

## Pipeline Config

### `models:` — provider setup

See [MODELS.md](MODELS.md) for the full field-by-field reference on
`models.embedding` and `models.llm`. Short version:

```yaml
models:
  embedding:
    backend: sentence_transformers      # or: transformers
    model: "sentence-transformers/all-MiniLM-L6-v2"
    device: null                        # auto-detect cuda > mps > cpu
    model_kwargs: {}                    # forwarded to the underlying library, unvalidated
    encode_kwargs: {}
  llm:
    base_url: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"       # env var NAME, never a literal key
    model: "gpt-4o-mini"
    temperature: 0.0
    extra_body: {}                      # provider-specific params (e.g. top_k)
```

### `data_source:` — where utterances come from

See [DATA_SOURCES.md](DATA_SOURCES.md) for the full guide.

```yaml
data_source:
  backend: local_file        # local_file | sqlite | bigquery | sqlalchemy
  sample_size: null          # cap corpus size for fast iteration; null = use everything
  sample_seed: 42
```

### `retrieval:` — Stage 2-4, cheap candidate generation

| Field | Default | What it does |
|---|---|---|
| `keyword_enabled`, `tfidf_enabled`, `bm25_enabled`, `fuzzy_enabled`, `phrase_matching_enabled` | all `true` | Toggle individual retrieval paths (spec §13's multi-path union) — useful for ablation, or to disable a path that's noisy for your corpus. |
| `fuzzy_score_cutoff` | 78.0 | Minimum rapidfuzz similarity (0-100) to count as a fuzzy match (spec §12.5 — misspelling tolerance). Lower = more permissive. |
| `*_top_k` (bm25/tfidf/fuzzy/keyword) | 5000/5000/2000/5000 | Per-path candidate cap before union. |
| `weight_lexical`/`weight_phrase`/`weight_keyword_coverage`/`weight_fuzzy` | 0.40/0.25/0.20/0.15 | Cheap-score blend (spec §14) — this score decides who survives to the semantic stage, not the final ranking. |
| `short_utterance_token_threshold` | 3 | At or below this token count, `short_utterance_lexical_boost` is added to the lexical weight (spec §43 — short utterances need more lexical trust, less semantic trust). |
| `reduction_strategy` | `top_k` | `top_k` (fixed count), `percentile` (adapts to corpus size — **recommended for corpora that vary a lot in size**), or `threshold` (fixed score cutoff). |
| `candidate_cap` | 8000 | Stage 4's hard reduction target (spec §15). |

### `semantic:` — Stage 5-7, candidate-only embeddings

| Field | Default | What it does |
|---|---|---|
| `enabled` | `true` | Set `false` for a pure-lexical pipeline (no embedding model needed at all — useful for the fastest possible iteration loop, or when the `embeddings` extra isn't installed). |
| `semantic_top_k` | 2000 | Hard cap on how many candidates survive Stage 6. |
| `similarity_threshold` | 0.15 | **Absolute sanity floor, not the primary gate.** |
| `use_percentile_reduction` | `true` | The primary gate: keep the query's own top N% by rank. **Important**: a fixed absolute cosine threshold does not generalize across topics or embedding models — the "ambient" similarity ceiling for genuinely relevant utterances varies a lot topic to topic. See [JOURNEY.md](JOURNEY.md) for the validation run that found this the hard way. |
| `semantic_top_percentile` | 80.0 | Keep the top (100-80)=20% of the candidate pool by semantic score. |
| `prototype_aggregation` | `weighted_topk` | How multiple prototypes (topic/description/examples) combine into one score per candidate: `max` (any single strong match wins) or `weighted_topk` (average of the top-K strongest, more stable when examples cover different phrasings of the same intent). |
| `use_contrastive` | `true` | Subtract negative-example similarity from positive (spec §46-47). Only active if you provided `negative_examples`. |
| `contrastive_weight` | 0.35 | How much the contrastive term matters vs. raw positive similarity. |

### `hybrid:` — Stage 7

```yaml
hybrid: { weight_lexical: 0.25, weight_semantic: 0.55, weight_phrase: 0.10, weight_coverage: 0.10 }
```
Combines lexical + semantic + phrase + keyword-coverage into one
`relevance_score`. Spec §21's explicit warning: don't assume semantic
always wins — a bare keyword like "APR" has almost no semantic context,
so lexical/phrase evidence keeps real weight here.

### `dedup:` — Stage 8

| Field | Default | What it does |
|---|---|---|
| `near_dup_cosine_threshold` | 0.965 | Above this embedding cosine similarity, two candidates are collapsed (keep the higher-scoring one). Only active when `semantic.enabled`. |
| `near_dup_token_jaccard_threshold` | 0.90 | Fallback when embeddings aren't available (lexical-only mode). |

### `clustering:` — Stage 9

| Field | Default | What it does |
|---|---|---|
| `algorithm` | `hdbscan` | Set `none` to skip clustering entirely (every candidate becomes its own singleton "cluster" — diversity selection still runs, just without subtopic grouping). Requires the `clustering` extra; falls back to `none` automatically (with a warning from `doctor`) if hdbscan isn't installed. |
| `min_cluster_size`, `min_samples` | 5, 3 | HDBSCAN's own parameters — lower values find more, smaller clusters. |
| `use_umap` | `false` | Reduce dimensionality before clustering (helps HDBSCAN on larger candidate pools; adds the `umap-learn` dependency, part of the `clustering` extra). |

### `selection:` — Stage 10-11, 27-30, the final budget

| Field | Default | What it does |
|---|---|---|
| `cohesion_weight` / `diversity_weight` | 0.65 / 0.35 | The core precision/diversity tradeoff (spec §27's Final Score formula). Higher cohesion_weight = cleaner but more repetitive; higher diversity_weight = broader coverage, more risk of a marginal example sneaking in. |
| `redundancy_threshold` | 0.90 | Hard cap: never select something this similar to an already-selected item, regardless of score. |
| `per_cluster_cap_fraction` | 0.35 | No single subtopic can consume more than this fraction of the budget (prevents "200 paraphrases of the same sentence," spec §28). |
| `min_cohesion_floor` | 0.40 | **Hard quality gate.** Below this, a candidate is never selected, no matter how empty its cluster's diversity slot is. Without this, a diversity mechanism will happily promote a barely-relevant cluster just because it exists — see [JOURNEY.md](JOURNEY.md). |
| `min_lexical_corroboration` / `semantic_only_confidence_bar` | 0.05 / 0.65 | A candidate with almost no lexical/phrase/keyword evidence ("semantic-only") is only trusted if its semantic score clears the higher bar. Guards against embedding-similarity noise on topics the model doesn't discriminate sharply. |

### `verification:` — Stage 12, opt-in

| Field | Default | What it does |
|---|---|---|
| `enabled` | `false` (`true` under `precision`) | The one deliberately expensive stage — an LLM call per candidate. |
| `max_candidates` | 60 | Never verify more than this many, regardless of budget. |
| `confidence_threshold` | 0.70 | Below this, a "relevant" verdict is still treated as a reject. |
| `shortlist_multiplier` | 2.5 | Selection first produces `max_examples × this` candidates, verification narrows THAT down, then a final selection pass trims to `max_examples` — so verification has real candidates to reject, not just the exact final N. |

---

## Presets at a glance

| | `precision` | `balanced` | `discovery` |
|---|---|---|---|
| `selection.min_cohesion_floor` | 0.55 | 0.40 | 0.25 |
| `selection.cohesion_weight` | 0.80 | 0.65 | 0.45 |
| `semantic.semantic_top_percentile` | 70 (top 30%) | 80 (top 20%) | 60 (top 40%) |
| `verification.enabled` | `true` | `false` | `false` |
| Typical result | Fewer, very clean examples | Balanced | More examples, broader net |

Full YAML for each: `fallback_curator/configs/{base,profile_precision,profile_discovery}.yaml`.
