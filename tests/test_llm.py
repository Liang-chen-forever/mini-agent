import pytest

import mini_agent.llm as llm_mod
from mini_agent.llm import LLMClient, LLMError


class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def _ok(content):
    return FakeResp(200, {"choices": [{"message": {"content": content}}]})


@pytest.fixture
def client():
    return LLMClient("test-key", "https://example.com", "test-model")


def test_missing_key_rejected():
    with pytest.raises(LLMError, match="DEEPSEEK_API_KEY"):
        LLMClient("", "https://example.com", "m")


def test_null_content_raises(client, monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: _ok(None))
    with pytest.raises(LLMError, match="不是字符串"):
        client.chat([{"role": "user", "content": "hi"}])


def test_401_no_retry(client, monkeypatch):
    calls = []

    def post(*a, **k):
        calls.append(1)
        return FakeResp(401, {"error": "bad key"})

    monkeypatch.setattr(llm_mod.requests, "post", post)
    with pytest.raises(LLMError, match="401"):
        client.chat([])
    assert len(calls) == 1  # 4xx 不重试


def test_5xx_retries_then_succeeds(client, monkeypatch):
    replies = iter([FakeResp(503), _ok("恢复了")])
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: next(replies))
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    assert client.chat([]) == "恢复了"