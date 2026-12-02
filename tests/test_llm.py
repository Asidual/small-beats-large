import pytest
from fake_api import json_reply, sse_reply

from sbl import llm
from sbl.llm import Endpoint, QuotaExhausted, call, embed, load_endpoints

MSGS = [{"role": "user", "content": "ciao"}]


def ep(url: str = "http://127.0.0.1:9/v1", **kw) -> Endpoint:
    data = {
        "name": "t",
        "base_url": url,
        "model": "m",
        "api_key_env": None,
        "supports_json_schema": True,
        "local": True,
    }
    data.update(kw)
    return Endpoint(**data)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def test_call_returns_text_and_timing(fake_api):
    fake_api.replies = [sse_reply('{"a"', ": 1}")]
    r = call(ep(fake_api.url), MSGS)
    assert r.error is None
    assert r.text == '{"a": 1}'
    assert r.latency_s > 0
    assert r.ttft_s is not None and r.ttft_s <= r.latency_s
    assert (r.tokens_in, r.tokens_out) == (12, 3)


def test_json_schema_sent_only_when_supported(fake_api):
    fake_api.replies = [sse_reply("{}")]
    schema = {"type": "object"}
    call(ep(fake_api.url, supports_json_schema=True), MSGS, json_schema=schema)
    body = fake_api.requests[-1]["json"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == schema
    call(ep(fake_api.url, supports_json_schema=False), MSGS, json_schema=schema)
    assert "response_format" not in fake_api.requests[-1]["json"]


def test_retry_then_success(fake_api):
    too_many = json_reply({"error": {"message": "x"}}, 429, {"retry-after": "0"})
    fake_api.replies = [too_many, too_many, sse_reply("ok")]
    assert call(ep(fake_api.url), MSGS).text == "ok"
    assert len(fake_api.requests) == 3


def test_quota_exhausted(fake_api):
    fake_api.replies = [json_reply({"error": {"message": "quota"}}, 429)]
    with pytest.raises(QuotaExhausted):
        call(ep(fake_api.url), MSGS)
    assert len(fake_api.requests) == 5


def test_server_error_recorded(fake_api):
    fake_api.replies = [json_reply({"error": {"message": "boom"}}, 500)]
    r = call(ep(fake_api.url), MSGS)
    assert r.text == ""
    assert r.error is not None and "500" in r.error
    assert len(fake_api.requests) == 5


def test_client_error_not_retried(fake_api):
    fake_api.replies = [json_reply({"error": {"message": "bad"}}, 400)]
    r = call(ep(fake_api.url), MSGS)
    assert r.error is not None and "400" in r.error
    assert len(fake_api.requests) == 1


def test_missing_api_key_env(monkeypatch):
    monkeypatch.delenv("X_KEY", raising=False)
    with pytest.raises(RuntimeError, match="X_KEY"):
        call(ep(api_key_env="X_KEY", local=False), MSGS)


def test_embed(fake_api):
    fake_api.replies = [
        json_reply(
            {
                "object": "list",
                "model": "m",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }
        )
    ]
    assert embed(ep(fake_api.url), ["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]


def test_load_endpoints(tmp_path):
    p = tmp_path / "e.yaml"
    p.write_text(
        "endpoints:\n  - name: a\n    base_url: http://x/v1\n    model: m\n"
        "    api_key_env: null\n    supports_json_schema: true\n    local: true\n",
        encoding="utf-8",
    )
    assert load_endpoints(p)["a"].base_url == "http://x/v1"


def test_repo_endpoints_file_loads():
    from sbl.paths import REPO_ROOT

    eps = load_endpoints(REPO_ROOT / "configs" / "endpoints.yaml")
    assert eps and all(e.name == k for k, e in eps.items())


def test_served_model_local(fake_api):
    body = (
        b'{"model_path": "E:/sbl/models/X-Q4_K_M.gguf", "build_info": "b1-abc", "model_alias": "a"}'
    )
    fake_api.get_routes = {"/props": json_reply_raw(body)}
    info = llm.served_model(ep(fake_api.url))
    assert info == {"model_file": "X-Q4_K_M.gguf", "server_build": "b1-abc"}


def test_served_model_not_llama_server(fake_api):
    assert llm.served_model(ep(fake_api.url)) == {}
    assert llm.served_model(ep(fake_api.url, local=False)) == {}


def json_reply_raw(body: bytes):
    from fake_api import Reply

    return Reply(body=body)
