from fallback_curator.config import PipelineConfig, QueryProfile, load_pipeline_config


def test_balanced_preset_loads_with_defaults():
    cfg = load_pipeline_config("balanced")
    assert cfg.profile == "balanced"
    assert cfg.retrieval.candidate_cap > 0
    assert cfg.models.embedding.backend == "sentence_transformers"
    assert cfg.models.llm.base_url.startswith("http")


def test_precision_and_discovery_presets_load_and_differ_from_balanced():
    balanced = load_pipeline_config("balanced")
    precision = load_pipeline_config("precision")
    discovery = load_pipeline_config("discovery")

    assert precision.selection.min_cohesion_floor > balanced.selection.min_cohesion_floor
    assert discovery.selection.diversity_weight > balanced.selection.diversity_weight
    assert precision.verification.enabled is True
    assert discovery.verification.enabled is False


def test_config_hash_is_stable_and_sensitive_to_changes():
    cfg1 = load_pipeline_config("balanced")
    cfg2 = load_pipeline_config("balanced")
    assert cfg1.hash() == cfg2.hash()

    cfg3 = cfg1.model_copy(deep=True)
    cfg3.selection.max_examples = 999
    assert cfg3.hash() != cfg1.hash()


def test_query_profile_all_query_texts_priority_order():
    profile = QueryProfile(
        topic="t", intent="i", description="d",
        synthetic_examples=["s1"], positive_examples=["p1"],
    )
    assert profile.all_query_texts() == ["t", "i", "d", "s1", "p1"]


def test_query_profile_fingerprint_changes_with_content():
    a = QueryProfile(topic="account closure")
    b = QueryProfile(topic="account opening")
    assert a.fingerprint() != b.fingerprint()


def test_pipeline_config_rejects_unknown_fields():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PipelineConfig.model_validate({"not_a_real_field": 1})
