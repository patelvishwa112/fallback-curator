from fallback_curator.config import QueryProfile
from fallback_curator.pipeline.query import build_query_variants, stem


def test_stem_maps_every_morphological_variant_to_the_same_root():
    # The exact stem string is an implementation detail; what matters is that
    # every variant of the same word collapses to ONE shared stem, regardless
    # of which form the analyst happened to type as the keyword.
    variants = ["close", "closing", "closed", "closes"]
    stems = {stem(v) for v in variants}
    assert len(stems) == 1, f"expected one shared stem, got {stems}"


def test_stem_does_not_over_shorten_short_words():
    # len(stem) must stay >= 3, else tiny words would become useless/wrong patterns
    assert stem("is") == "is"
    assert stem("as") == "as"


def test_multiword_keywords_get_phrase_matching_not_a_broken_stem_pattern():
    # Regression test for the "green card" -> bare "card" bug (findings.md 0.5):
    # multi-word keywords must NOT get a stem pattern built from the last word
    # alone, and must appear in `phrases` for exact-phrase matching instead.
    profile = QueryProfile(topic="t", keywords=["green card", "visa"])
    qv = build_query_variants(profile)
    assert "green card" not in qv.keyword_stem_patterns
    assert "green card" in qv.phrases
    assert "visa" in qv.keyword_stem_patterns  # single-word keyword: stem pattern is fine


def test_keyword_stem_pattern_matches_morphological_variants():
    profile = QueryProfile(topic="t", keywords=["close"])
    qv = build_query_variants(profile)
    pattern = qv.keyword_stem_patterns["close"]
    for variant in ["close", "closing", "closed", "closes"]:
        assert pattern.search(variant), variant
    assert not pattern.search("disclose")  # \b word boundary must hold


def test_query_variants_dedupe_and_normalize():
    profile = QueryProfile(
        topic="Close Account", description="close account",
        synthetic_examples=["How do I close my account?"],
    )
    qv = build_query_variants(profile)
    assert "close account" in qv.normalized_query_texts
    assert len(qv.normalized_query_texts) == len(set(qv.normalized_query_texts))


def test_negative_examples_kept_separate_from_positive_query_texts():
    profile = QueryProfile(topic="t", negative_examples=["why was my account closed"])
    qv = build_query_variants(profile)
    assert "why was my account closed" in qv.normalized_negative_texts
    assert "why was my account closed" not in qv.normalized_query_texts
