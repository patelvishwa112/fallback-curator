"""Stage 12: expensive verification (spec §31-33) -- opt-in, run ONLY on
the final shortlist, never the full candidate pool. Talks to whichever
OpenAI-compatible endpoint your config points at (`models.llm.*`).

No subprocess isolation here, unlike a locally-resident embedding model:
an HTTP call to a chat-completions endpoint carries no local memory
footprint worth isolating it for. If you swap in a LOCAL LLM server later
(Ollama, vLLM, LM Studio, oMLX-serve), it already speaks the same
OpenAI-compatible API, so nothing here changes -- only `models.llm.base_url`.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from jinja2 import Template

from fallback_curator.config import LlmModelCfg, QueryProfile, VerificationCfg
from fallback_curator.llm import OpenAICompatibleLLM

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "verify.jinja"
_PROMPT_TEMPLATE = _PROMPT_PATH.read_text()
_DEFAULT_RESULT = {"relevant": False, "confidence": 0.0, "reason": "PARSE_FAILED"}


def _render_prompt(profile: QueryProfile, candidate_text: str) -> str:
    return Template(_PROMPT_TEMPLATE).render(
        topic=profile.topic,
        description=profile.description or profile.intent,
        positive_examples=list(profile.positive_examples) + list(profile.synthetic_examples),
        negative_examples=list(profile.negative_examples),
        candidate=candidate_text,
    )


def verify_candidates(
    df: pd.DataFrame,
    profile: QueryProfile,
    verification_cfg: VerificationCfg,
    llm_cfg: LlmModelCfg,
    cache_dir: str | Path | None = "artifacts/llm_cache",
) -> tuple[pd.DataFrame, dict]:
    """Runs verification on the top `verification_cfg.max_candidates` rows
    of `df` (already ranked by an upstream score) and merges
    verification_relevant/verification_confidence/verification_reason
    columns back in. Rows beyond max_candidates get NaN/None (never
    verified, not rejected -- callers must show this as "not checked",
    not "failed")."""
    out = df.copy()
    out["verification_relevant"] = pd.NA
    out["verification_confidence"] = float("nan")
    out["verification_reason"] = pd.NA

    if not verification_cfg.enabled or len(out) == 0:
        return out, {"skipped": True, "n_verified": 0}

    sort_col = next((c for c in ("final_score", "relevance_score", "cheap_score") if c in out), None)
    ranked = out.sort_values(sort_col, ascending=False) if sort_col else out
    to_verify = ranked.head(verification_cfg.max_candidates)

    llm = OpenAICompatibleLLM(llm_cfg, cache_dir=cache_dir)

    results: dict[str, dict] = {}
    n_cache_hits = 0
    t0 = time.time()
    for row in to_verify.itertuples():
        prompt = _render_prompt(profile, row.utterance_text)
        parsed, resp = llm.chat_json(prompt, max_tokens=llm_cfg.max_tokens, default=_DEFAULT_RESULT)
        if resp.cache_hit:
            n_cache_hits += 1
        results[row.utterance_id] = parsed
    elapsed = time.time() - t0

    for uid, r in results.items():
        mask = out["utterance_id"] == uid
        out.loc[mask, "verification_relevant"] = bool(r.get("relevant", False))
        out.loc[mask, "verification_confidence"] = float(r.get("confidence", 0.0))
        out.loc[mask, "verification_reason"] = str(r.get("reason", ""))[:200]

    n_uncached = max(1, len(results) - n_cache_hits)
    telemetry = {
        "skipped": False,
        "n_verified": len(results),
        "n_cache_hits": n_cache_hits,
        "wall_clock_sec": elapsed,
        "model": llm_cfg.model,
        "seconds_per_uncached_call": elapsed / n_uncached,
    }
    return out, telemetry


def apply_verification_gate(df: pd.DataFrame, cfg: VerificationCfg) -> pd.DataFrame:
    """Drops verified-and-rejected rows below the confidence threshold.
    Rows never sent to the verifier (NaN) pass through untouched -- lack
    of verification is not the same as failing it."""
    if not cfg.enabled or "verification_relevant" not in df:
        return df
    verified_mask = df["verification_relevant"].notna()
    reject_mask = verified_mask & (
        (df["verification_relevant"] == False)
        | (df["verification_confidence"] < cfg.confidence_threshold)
    )
    return df[~reject_mask].reset_index(drop=True)
