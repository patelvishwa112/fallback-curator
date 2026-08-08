"""Orchestrates stages 0-13 into one `run_curation()` call (spec §9's
architecture list end to end). This is the ONE place stage order is
defined; every stage module is a stateless function over DataFrames, so
each is independently testable and independently reusable (e.g. an eval
harness can call `generate_candidates()` alone to test lexical-only
recall, without going through the whole pipeline).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fallback_curator.config import PipelineConfig, QueryProfile
from fallback_curator.pipeline.clustering import ClusterInfo, cluster_candidates
from fallback_curator.pipeline.dedup import exact_dedup, near_dedup
from fallback_curator.pipeline.hybrid import hybrid_score
from fallback_curator.pipeline.lexical import LexicalIndex, generate_candidates, reduce_candidates
from fallback_curator.pipeline.query import build_query_variants
from fallback_curator.pipeline.selection import compute_cohesion_scores, select_curated_set
from fallback_curator.pipeline.semantic import reduce_by_semantic, semantic_enrich
from fallback_curator.pipeline.verification import apply_verification_gate, verify_candidates


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class FunnelStep:
    stage: str
    count: int
    seconds: float = 0.0


@dataclass
class CurationRunResult:
    run_id: str
    profile: QueryProfile
    config: PipelineConfig
    funnel: list[FunnelStep]
    curated: pd.DataFrame
    cluster_infos: list[ClusterInfo]
    all_candidates: pd.DataFrame
    telemetry: dict = field(default_factory=dict)
    corpus_size: int = 0
    started_at: str = ""
    finished_at: str = ""
    wall_clock_sec: float = 0.0


def run_curation(
    index: LexicalIndex,
    profile: QueryProfile,
    config: PipelineConfig,
    run_id: str | None = None,
) -> CurationRunResult:
    run_id = run_id or new_run_id()
    started_at = _now_iso()
    t_start = time.time()
    funnel: list[FunnelStep] = [FunnelStep("historical_corpus", index.n_docs)]
    telemetry: dict = {}

    # Stage 1: query normalization / variants
    qv = build_query_variants(profile)

    # Stage 2-4: cheap lexical retrieval + reduction
    cs = generate_candidates(index, qv, config.retrieval)
    reduced = reduce_candidates(cs.candidates, config.retrieval)
    funnel.append(FunnelStep("lexical_candidate_union", cs.set_sizes["union"], cs.timings["total_sec"]))
    funnel.append(FunnelStep("lexical_reduced", len(reduced)))
    telemetry["lexical"] = {"set_sizes": cs.set_sizes, "timings": cs.timings}

    # Stage 5-6: embed candidates only + semantic reduction
    sem = semantic_enrich(reduced, profile, config.semantic, config.models.embedding)
    sem = reduce_by_semantic(sem, config.semantic)
    funnel.append(FunnelStep("semantic_kept", len(sem.candidates), sem.telemetry.get("embed_seconds", 0.0)))
    telemetry["semantic"] = sem.telemetry

    # Stage 7: hybrid scoring
    hy = hybrid_score(sem.candidates, config.hybrid)

    # Stage 8: dedup (exact, then near-duplicate)
    deduped, n_exact = exact_dedup(hy)
    funnel.append(FunnelStep("after_exact_dedup", len(deduped)))

    emb_by_id = (
        dict(zip(sem.candidates["utterance_id"], sem.candidate_embeddings))
        if sem.candidate_embeddings.shape[0] else {}
    )
    emb_aligned = (
        np.stack([emb_by_id[u] for u in deduped["utterance_id"]]) if emb_by_id and len(deduped) else None
    )
    deduped2, dedup_stats, emb_aligned2 = near_dedup(deduped, emb_aligned, config.dedup)
    funnel.append(FunnelStep("after_near_dedup", len(deduped2)))
    telemetry["dedup"] = {"exact_removed": n_exact, **dedup_stats}

    # Stage 9: clustering
    cluster_space = emb_aligned2 if emb_aligned2 is not None else np.zeros((len(deduped2), 0))
    clustered, cluster_infos = cluster_candidates(deduped2, cluster_space, config.clustering)
    funnel.append(FunnelStep("clustered_pool", len(clustered)))
    telemetry["clustering"] = {"n_clusters": len(cluster_infos)}

    # Stage 10: cohesion
    clustered = clustered.copy()
    clustered["cohesion_score"] = compute_cohesion_scores(clustered, cluster_infos)

    # Stage 11 + 27-30: diversity selection; Stage 12: optional verification
    if config.verification.enabled and len(clustered) > 0:
        shortlist_n = min(
            len(clustered),
            max(profile.max_examples, int(profile.max_examples * config.verification.shortlist_multiplier)),
        )
        shortlist = select_curated_set(clustered, emb_aligned2, cluster_infos, config.selection, shortlist_n)
        funnel.append(FunnelStep("pre_verification_shortlist", len(shortlist)))

        verified, verify_tel = verify_candidates(
            shortlist, profile, config.verification, config.models.llm
        )
        telemetry["verification"] = verify_tel
        gated = apply_verification_gate(verified, config.verification)
        funnel.append(FunnelStep("after_verification_gate", len(gated), verify_tel.get("wall_clock_sec", 0.0)))

        gated_cluster_ids = set(gated["cluster_id"]) if len(gated) else set()
        gated_cluster_infos = [c for c in cluster_infos if c.cluster_id in gated_cluster_ids]
        emb_gated = None
        if emb_aligned2 is not None and len(gated):
            pos_by_id = {u: i for i, u in enumerate(deduped2["utterance_id"])}
            emb_gated = emb_aligned2[[pos_by_id[u] for u in gated["utterance_id"]]]
        final = select_curated_set(gated, emb_gated, gated_cluster_infos, config.selection, profile.max_examples)
    else:
        telemetry["verification"] = {"skipped": True}
        final = select_curated_set(clustered, emb_aligned2, cluster_infos, config.selection, profile.max_examples)

    funnel.append(FunnelStep("final_curated", len(final)))
    finished_at = _now_iso()

    return CurationRunResult(
        run_id=run_id, profile=profile, config=config, funnel=funnel, curated=final,
        cluster_infos=cluster_infos, all_candidates=clustered, telemetry=telemetry,
        corpus_size=index.n_docs, started_at=started_at, finished_at=finished_at,
        wall_clock_sec=time.time() - t_start,
    )
