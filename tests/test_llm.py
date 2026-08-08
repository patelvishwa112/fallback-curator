
import pytest

openai = pytest.importorskip("openai", reason="pip install fallback-curator[llm]")

from fallback_curator.config import LlmModelCfg
from fallback_curator.llm.openai_compatible import (
    LLMConfigError,
    OpenAICompatibleLLM,
    ResponseCache,
    _extract_json,
)


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeUsage:
    def __init__(self, tokens_in, tokens_out):
        self.prompt_tokens = tokens_in
        self.completion_tokens = tokens_out


class _FakeResponse:
    def __init__(self, content, tokens_in=10, tokens_out=5):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage(tokens_in, tokens_out)


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeChat:
    def __init__(self, responses):
        self.completions = _FakeCompletions(responses)


class _FakeClient:
    def __init__(self, responses):
        self.chat = _FakeChat(responses)


def _make_llm(monkeypatch, responses, cache_dir=None, env_key="OPENAI_API_KEY", env_value="sk-test"):
    monkeypatch.setenv(env_key, env_value)
    cfg = LlmModelCfg(base_url="https://api.openai.com/v1", api_key_env=env_key, model="gpt-4o-mini")
    llm = OpenAICompatibleLLM(cfg, cache_dir=cache_dir)
    llm.client = _FakeClient(responses)
    return llm


def test_extract_json_handles_markdown_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_handles_surrounding_commentary():
    assert _extract_json('Sure, here you go: {"relevant": true, "confidence": 0.9} thanks!') == {
        "relevant": True, "confidence": 0.9,
    }


def test_extract_json_raises_on_no_json():
    with pytest.raises(ValueError):
        _extract_json("no json here at all")


def test_missing_api_key_for_hosted_provider_raises_config_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = LlmModelCfg(base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY")
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        OpenAICompatibleLLM(cfg)


def test_missing_api_key_for_local_server_does_not_raise(monkeypatch):
    monkeypatch.delenv("MY_LOCAL_KEY", raising=False)
    cfg = LlmModelCfg(base_url="http://localhost:11434/v1", api_key_env="MY_LOCAL_KEY", model="llama3.1")
    # Local/self-hosted servers often don't check the key -- should not raise.
    llm = OpenAICompatibleLLM(cfg)
    assert llm is not None


def test_chat_json_parses_valid_response(monkeypatch):
    llm = _make_llm(monkeypatch, [_FakeResponse('{"relevant": true, "confidence": 0.9, "reason": "on topic"}')])
    parsed, resp = llm.chat_json("some prompt", default={"relevant": False})
    assert parsed == {"relevant": True, "confidence": 0.9, "reason": "on topic"}
    assert resp.cache_hit is False


def test_chat_json_retries_on_malformed_response_then_succeeds(monkeypatch):
    llm = _make_llm(
        monkeypatch,
        [_FakeResponse("not json at all"), _FakeResponse('{"relevant": false, "confidence": 0.1, "reason": "off topic"}')],
    )
    parsed, _resp = llm.chat_json("some prompt", default={"relevant": True})
    assert parsed["relevant"] is False
    assert len(llm.client.chat.completions.calls) == 2


def test_chat_json_falls_back_to_default_after_max_retries(monkeypatch):
    llm = _make_llm(monkeypatch, [_FakeResponse("garbage"), _FakeResponse("still garbage"), _FakeResponse("nope")])
    default = {"relevant": False, "confidence": 0.0, "reason": "PARSE_FAILED"}
    parsed, _resp = llm.chat_json("prompt", default=default, max_retries=2)
    assert parsed == default


def test_extra_body_and_sampling_params_are_forwarded(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = LlmModelCfg(
        base_url="http://localhost:11434/v1", api_key_env="OPENAI_API_KEY", model="llama3.1",
        temperature=0.2, top_p=0.9, max_tokens=64, stop=["\n\n"], extra_body={"top_k": 40},
    )
    llm = OpenAICompatibleLLM(cfg)
    llm.client = _FakeClient([_FakeResponse("hello")])
    llm.chat("hi")
    call = llm.client.chat.completions.calls[0]
    assert call["temperature"] == 0.2
    assert call["top_p"] == 0.9
    assert call["max_tokens"] == 64
    assert call["stop"] == ["\n\n"]
    assert call["extra_body"] == {"top_k": 40}


def test_response_cache_round_trip(tmp_path):
    cache = ResponseCache(tmp_path)
    key = ResponseCache.key("model-a", "prompt text", {"temperature": 0.0})
    assert cache.get(key) is None
    cache.set(key, {"text": "cached response"})
    assert cache.get(key) == {"text": "cached response"}


def test_chat_uses_cache_on_second_call(monkeypatch, tmp_path):
    llm = _make_llm(monkeypatch, [_FakeResponse("first real call")], cache_dir=tmp_path)
    r1 = llm.chat("same prompt")
    assert r1.cache_hit is False
    assert r1.text == "first real call"

    r2 = llm.chat("same prompt")
    assert r2.cache_hit is True
    assert r2.text == "first real call"
    # only one real API call should have happened
    assert len(llm.client.chat.completions.calls) == 1
