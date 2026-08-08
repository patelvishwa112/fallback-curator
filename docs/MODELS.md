# Swapping models

Every model is configured, never hardcoded. This document covers both
providers in full: embeddings (Stage 5-7) and the LLM verifier (Stage 12).

## Embeddings

```yaml
models:
  embedding:
    backend: sentence_transformers   # or: transformers
    model: "sentence-transformers/all-MiniLM-L6-v2"
    device: null                     # null = auto-detect cuda > mps > cpu; or force "cpu"/"cuda"/"mps"
    trust_remote_code: false
    batch_size: 64
    normalize: true                  # unit-normalize output vectors (cosine similarity assumes this)
    max_length: null                 # null = model's own default
    pooling: mean                    # transformers backend only: mean | cls
    model_kwargs: {}
    encode_kwargs: {}
    tokenizer_kwargs: {}
```

### Which backend?

- **`sentence_transformers`** (default): the right choice for the vast
  majority of published embedding models — anything with a
  `sentence-transformers` wrapper on the Hugging Face Hub (BGE, GTE, E5,
  jina-embeddings, MiniLM, mpnet, ...). Just change `model`.
- **`transformers`**: raw `AutoModel` + `AutoTokenizer` + manual mean/CLS
  pooling. Use this for a model with no sentence-transformers wrapper, or
  when you need to control tokenization/pooling directly.

### `model_kwargs` / `encode_kwargs` / `tokenizer_kwargs`

These are forwarded **unvalidated** to the underlying library call —
anything that library accepts, you can pass:

```yaml
models:
  embedding:
    backend: sentence_transformers
    model: "jinaai/jina-embeddings-v3"
    trust_remote_code: true                # required for some custom-code models
    model_kwargs:
      torch_dtype: float16                  # -> SentenceTransformer(..., model_kwargs={"torch_dtype": "float16"})
    encode_kwargs:
      prompt_name: "retrieval.query"         # -> model.encode(texts, prompt_name="retrieval.query")
```

Many recent embedding models (jina-v3+, e5-instruct, BGE-instruct) use a
**task prompt** that changes how the model embeds text depending on
whether it's a "query" or a "document" — check the model card on Hugging
Face for the exact `prompt_name`/`task` string it expects and put it in
`encode_kwargs`.

### `transformers` backend example

```yaml
models:
  embedding:
    backend: transformers
    model: "BAAI/bge-small-en-v1.5"
    pooling: cls              # BGE models use CLS-token pooling, not mean pooling
    max_length: 512
    model_kwargs:
      torch_dtype: float16
```

### Swapping to a hosted embeddings API instead of a local model

The `EmbeddingProvider` interface is two methods:

```python
class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...
    @property
    def dim(self) -> int: ...
```

Anything with this shape works — you don't need to inherit from anything.
To call a hosted embeddings API (OpenAI's `/embeddings` endpoint, Cohere,
a company-internal service):

```python
import numpy as np
import openai

class OpenAIEmbeddingProvider:
    def __init__(self, model="text-embedding-3-small"):
        self.client = openai.OpenAI()
        self.model = model
        self._dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # unit-normalize

    @property
    def dim(self) -> int:
        return self._dim
```

Then pass it directly wherever a `PipelineConfig`-driven call would
otherwise construct one, e.g. by calling
`fallback_curator.pipeline.semantic.semantic_enrich(..., embedding_cfg=...)`
with your own thin wrapper, or monkey-patch
`fallback_curator.embeddings.get_embedding_provider` in your own script.
(A first-class `custom` backend in `PipelineConfig` may land in a future
release — PRs welcome.)

---

## LLM verification (any OpenAI-compatible endpoint)

```yaml
models:
  llm:
    base_url: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"    # NAME of an environment variable -- never a literal key here
    model: "gpt-4o-mini"
    temperature: 0.0
    top_p: 1.0
    max_tokens: 120                   # "max_new_tokens" in HF terms -- OpenAI's API calls it max_tokens
    stop: null                        # list of stop sequences, e.g. ["\n\n"]
    timeout_seconds: 60
    max_retries: 3
    extra_body: {}                    # provider-specific params not in the OpenAI spec, e.g. top_k
```

"OpenAI-compatible" means anything speaking the same
`/v1/chat/completions` wire format — this is a much longer list than just
OpenAI itself:

| Provider | `base_url` | Notes |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `api_key_env` must point to a real key |
| Azure OpenAI | your resource's endpoint | see Azure-specific note below |
| Ollama (local) | `http://localhost:11434/v1` | any key value works, Ollama ignores it |
| vLLM (self-hosted) | `http://<host>:8000/v1` | supports `extra_body: {top_k: ...}` |
| LM Studio (local) | `http://localhost:1234/v1` | any key value works |
| oMLX-serve (local, Apple Silicon) | `http://localhost:8000/v1` | any key value works |
| Groq | `https://api.groq.com/openai/v1` | real key required |
| together.ai | `https://api.together.xyz/v1` | real key required |
| A company-internal gateway | wherever it lives | as long as it speaks the same API shape |

### Why `top_k` lives in `extra_body`, not as a top-level field

The standard OpenAI Chat Completions API does not define `top_k` — it's a
sampling parameter from the Hugging Face/vLLM/Ollama world, not the
OpenAI one. Servers that support it (Ollama, vLLM) accept it via a
provider-specific `extra_body` passthrough rather than a first-class API
field. The same goes for anything else your specific server accepts that
OpenAI's own API doesn't define — `repetition_penalty`, `min_p`,
whatever it is, put it in `extra_body`:

```yaml
models:
  llm:
    base_url: "http://localhost:11434/v1"
    model: "llama3.1"
    extra_body:
      top_k: 40
      repeat_penalty: 1.1
```

### Local servers and API keys

`api_key_env` names an environment variable. If that variable isn't set:

- If `base_url` looks like a hosted provider (contains `api.openai.com`
  or `azure`), fallback-curator raises a clear error immediately —
  a missing key for a real hosted provider is almost always a mistake
  worth catching before you burn a verification run's worth of 401s.
- Otherwise (any other `base_url` — assumed to be a local/self-hosted
  server), it proceeds with a placeholder value, since Ollama/vLLM/LM
  Studio/oMLX-serve typically don't check the key at all.

### Azure OpenAI specifics

Azure's endpoint shape and auth differ slightly from OpenAI's own API
(deployment names instead of model names, an `api-version` query param).
The `openai` Python package's `AzureOpenAI` client handles this, but
`OpenAICompatibleLLM` currently targets the plain `OpenAI` client
constructor. If you're on Azure, either front it with an OpenAI-
compatible proxy, or construct `AzureOpenAI` yourself and pass it into
`fallback_curator.llm.OpenAICompatibleLLM.client` after construction
(same pattern the test suite uses to inject a fake client — see
`tests/test_llm.py`).

### Response caching

Every verification call is cached to `artifacts/llm_cache/` by a hash of
`(model, prompt, sampling params)`. Re-running the same verification pass
(e.g. while tuning an unrelated stage) costs nothing after the first pass
— delete that directory to force fresh calls.

### Cost/latency expectations

Verification is intentionally the LAST and smallest-scale stage — by
design it only ever sees `verification.max_candidates` rows (default 60),
never the full corpus or even the full candidate pool. With a fast small
model (e.g. a 2-4B local model, or `gpt-4o-mini`), expect roughly 1-2
seconds per uncached call; a run of 60 candidates is on the order of a
minute, not longer. If it feels slow, `verification.max_candidates` is
the first knob to check.
