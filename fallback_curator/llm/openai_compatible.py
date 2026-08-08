"""Any OpenAI-compatible chat-completions endpoint, used for the optional
Stage 12 SLM verification pass (spec §31-32).

"OpenAI-compatible" covers a lot more than OpenAI itself: Azure OpenAI,
Ollama (`http://localhost:11434/v1`), vLLM, LM Studio, oMLX-serve,
text-generation-webui, together.ai, Groq, a company-internal gateway --
anything speaking the same `/chat/completions` wire format. Point
`models.llm.base_url` at it and set `models.llm.api_key_env` to whichever
environment variable holds the key (local servers often ignore the key
entirely, in which case any non-empty placeholder works).

No subprocess isolation here (unlike a locally-resident model) -- an HTTP
call carries no in-process memory footprint worth isolating, so
verification runs directly in the calling process.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from fallback_curator.config import LlmModelCfg


class LLMConfigError(RuntimeError):
    """Raised for setup problems (missing API key, missing `openai`
    package) -- distinct from a runtime API error, so callers can give a
    actionable message instead of a raw stack trace."""


@dataclass
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    cache_hit: bool = False


class ResponseCache:
    """Flat-file JSON cache keyed by sha256(model|params|prompt). Makes
    iterative development (re-running the same verification pass while
    tuning an unrelated stage) free after the first pass, and makes
    experiment runs reproducible."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: str, prompt: str, params: dict) -> str:
        blob = json.dumps({"model": model, "prompt": prompt, "params": params}, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def get(self, key: str) -> dict | None:
        p = self.dir / f"{key}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def set(self, key: str, value: dict) -> None:
        (self.dir / f"{key}.json").write_text(json.dumps(value))


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no JSON object found in LLM response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


class OpenAICompatibleLLM:
    def __init__(self, cfg: LlmModelCfg, cache_dir: str | Path | None = None):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMConfigError(
                "The 'openai' package is required for LLM verification. "
                "Install with: pip install fallback-curator[llm]"
            ) from e

        api_key = os.environ.get(cfg.api_key_env)
        if not api_key:
            # Many local/self-hosted OpenAI-compatible servers (Ollama, vLLM,
            # LM Studio) don't check the key at all -- don't hard-fail, but
            # warn loudly so a real hosted-provider misconfiguration (a
            # genuinely missing OpenAI key) isn't silently swallowed into a
            # confusing 401 three calls later.
            api_key = "not-needed-for-local-servers"
            if "api.openai.com" in cfg.base_url or "azure" in cfg.base_url.lower():
                raise LLMConfigError(
                    f"models.llm.base_url ({cfg.base_url!r}) looks like a hosted provider, but "
                    f"environment variable {cfg.api_key_env!r} is not set. Set it before running "
                    f"verification, e.g.: export {cfg.api_key_env}=sk-..."
                )

        self.cfg = cfg
        self.client = OpenAI(
            base_url=cfg.base_url, api_key=api_key, timeout=cfg.timeout_seconds, max_retries=cfg.max_retries
        )
        self.cache = ResponseCache(cache_dir) if cache_dir else None

    def _params(self, max_tokens: int | None, temperature: float | None) -> dict:
        params = {
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if self.cfg.stop:
            params["stop"] = self.cfg.stop
        if self.cfg.extra_body:
            params["extra_body"] = self.cfg.extra_body
        return params

    def chat(self, prompt: str, max_tokens: int | None = None, temperature: float | None = None) -> LLMResponse:
        """Single-turn chat completion. Returns raw text -- use `chat_json`
        for the structured-output verification prompt."""
        params = self._params(max_tokens, temperature)
        cache_key = None
        if self.cache is not None:
            cache_key = ResponseCache.key(self.cfg.model, prompt, params)
            cached = self.cache.get(cache_key)
            if cached is not None and not cached.get("failed"):
                return LLMResponse(cached["text"], 0, 0, cache_hit=True)

        resp = self.client.chat.completions.create(
            model=self.cfg.model, messages=[{"role": "user", "content": prompt}], **params
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        if self.cache is not None and cache_key is not None:
            self.cache.set(cache_key, {"text": text})
        return LLMResponse(
            text=text,
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
        )

    def chat_json(
        self, prompt: str, max_tokens: int | None = None, default: dict | None = None, max_retries: int = 2
    ) -> tuple[dict, LLMResponse]:
        """Chat completion that requires valid JSON output. Retries with a
        repair instruction appended on parse failure; falls back to
        `default` (or {}) after `max_retries` failed attempts."""
        attempt_prompt = prompt
        last_response = LLMResponse("", 0, 0)
        for attempt in range(max_retries + 1):
            resp = self.chat(attempt_prompt, max_tokens=max_tokens)
            last_response = resp
            try:
                return _extract_json(resp.text), resp
            except (ValueError, json.JSONDecodeError):
                attempt_prompt = (
                    prompt
                    + "\n\nYour previous response was not valid JSON. Return ONLY a single valid "
                    "JSON object, no markdown fences, no commentary, matching the schema above."
                )
                continue
        return (default or {}), last_response
