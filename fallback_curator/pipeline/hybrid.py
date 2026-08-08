"""Stage 7: hybrid scoring (spec §21). Combines lexical + semantic +
phrase + keyword-coverage evidence into one `relevance_score`.

Spec §21 explicit warning: don't assume semantic similarity is always
superior -- short utterances ("APR") can have almost no semantic context,
so lexical/phrase/keyword evidence keeps its own weight here too rather
than being subsumed into "semantic wins by default."
"""
from __future__ import annotations

import pandas as pd

from fallback_curator.config import HybridCfg


def hybrid_score(df: pd.DataFrame, cfg: HybridCfg) -> pd.DataFrame:
    out = df.copy()
    semantic = out.get("semantic_score", 0.0)
    out["relevance_score"] = (
        cfg.weight_lexical * out["lexical_score"]
        + cfg.weight_semantic * semantic
        + cfg.weight_phrase * out["phrase_score"]
        + cfg.weight_coverage * out["keyword_coverage"]
    )
    return out.sort_values("relevance_score", ascending=False).reset_index(drop=True)
