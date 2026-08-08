"""fallback-curator: mine historical chatbot fallback utterances into a
bounded, diverse, high-precision curated dataset -- lexical retrieval
first, embeddings generated only for the survivors, no precomputed
embedding index required.

Quickstart:

    from fallback_curator import (
        load_pipeline_config, load_and_prepare_corpus, build_index,
        run_curation, QueryProfile,
    )

    cfg = load_pipeline_config("balanced")
    corpus, stats = load_and_prepare_corpus(cfg)
    index = build_index(corpus, cfg)

    profile = QueryProfile(
        topic="savings account closure",
        description="Customer wants information about closing their savings account.",
        positive_examples=["How do I close my savings account?"],
        negative_examples=["Why was my account closed?"],
        max_examples=200,
    )
    result = run_curation(index, profile, cfg)
    print(result.curated[["utterance_text", "final_score"]])

See docs/GETTING_STARTED.md for the full walkthrough, docs/CONFIGURATION.md
for every tunable, and docs/JOURNEY.md for how this architecture was
validated against the original spec.
"""
from fallback_curator.config import (
    PipelineConfig,
    QueryProfile,
    load_pipeline_config,
    load_query_profile,
)
from fallback_curator.corpus import build_index, load_and_prepare_corpus
from fallback_curator.pipeline import CurationRunResult, FunnelStep, run_curation

__version__ = "0.1.0"

__all__ = [
    "CurationRunResult",
    "FunnelStep",
    "PipelineConfig",
    "QueryProfile",
    "__version__",
    "build_index",
    "load_and_prepare_corpus",
    "load_pipeline_config",
    "load_query_profile",
    "run_curation",
]
