import json

import pytest
from fake_api import Reply, sse_reply
from typer.testing import CliRunner

from sbl import llm
from sbl.cli import app
from sbl.data import Item, read_jsonl, write_jsonl
from sbl.evaluate.run import (
    EvalAborted,
    EvalConfig,
    Prediction,
    build_messages,
    load_config,
    run,
)
from sbl.llm import Endpoint, QuotaExhausted
from sbl.schema import RouterOutput

GOOD = '{"intent": "qa", "acts": ["gdpr"], "complexity": "simple", "search_query": "q"}'


def item(i: int, text: str | None = None) -> Item:
    gold = RouterOutput(intent="qa", acts=["gdpr"], complexity="simple", search_query=f"q{i}")
    return Item(
        id=f"d-{i}",
        text=text or f"domanda {i}",
        lang="it",
        origin="public_qa",
        source="s",
        gold=gold,
    )


def cfg(**kw) -> EvalConfig:
    data = {"name": "t", "endpoint": "fake", "prompt": "fewshot", "fewshot_path": None, "warmup": 0}
    data.update(kw)
    return EvalConfig(**data)


def ep(url: str) -> Endpoint:
    return Endpoint(
        name="fake",
        base_url=url,
        model="m",
        api_key_env=None,
        supports_json_schema=True,
        local=True,
    )


def completions(api) -> list[dict]:
    return [r for r in api.requests if r["path"].endswith("/chat/completions")]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def test_fewshot_messages():
    shots = [item(1, "esempio uno"), item(2, "esempio due")]
    msgs = build_messages(cfg(), "la mia domanda", shots)
    assert msgs[0]["role"] == "system"
    assert "router" in msgs[0]["content"] and "Labelling guide" in msgs[0]["content"]
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == "esempio uno"
    assert json.loads(msgs[2]["content"]) == shots[0].gold.model_dump()
    assert msgs[-1]["content"] == "la mia domanda"


def test_short_prompt_has_no_examples():
    msgs = build_messages(cfg(prompt="short"), "domanda", [item(1)])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert len(msgs[0]["content"]) < 300


def test_run_records_predictions(fake_api, tmp_path):
    fake_api.replies = [sse_reply(GOOD, usage=(50, 20))]
    out = tmp_path / "p.jsonl"
    run(cfg(), [item(1), item(2)], out, ep=ep(fake_api.url))
    preds = read_jsonl(out, Prediction)
    assert [p.item_id for p in preds] == ["d-1", "d-2"]
    assert preds[0].parsed == RouterOutput.model_validate_json(GOOD)
    assert preds[0].tokens_in == 50 and preds[0].latency_s > 0 and preds[0].config == "t"


def test_run_resumes(fake_api, tmp_path):
    items = [item(i) for i in range(1, 6)]
    out = tmp_path / "p.jsonl"
    fake_api.replies = [sse_reply(GOOD), sse_reply(GOOD), Reply(status=429, body=b"{}")]
    with pytest.raises(QuotaExhausted):
        run(cfg(), items, out, ep=ep(fake_api.url))
    assert [p.item_id for p in read_jsonl(out, Prediction)] == ["d-1", "d-2"]

    fake_api.requests.clear()
    fake_api.replies = [sse_reply(GOOD)]
    run(cfg(), items, out, ep=ep(fake_api.url))
    assert [p.item_id for p in read_jsonl(out, Prediction)] == [f"d-{i}" for i in range(1, 6)]
    asked = [r["json"]["messages"][-1]["content"] for r in completions(fake_api)]
    assert asked == ["domanda 3", "domanda 4", "domanda 5"]


def test_warmup_not_recorded(fake_api, tmp_path):
    fake_api.replies = [sse_reply(GOOD)]
    out = tmp_path / "p.jsonl"
    run(cfg(warmup=3), [item(1), item(2)], out, ep=ep(fake_api.url))
    assert len(completions(fake_api)) == 5
    assert len(read_jsonl(out, Prediction)) == 2


def test_invalid_output_recorded(fake_api, tmp_path):
    fake_api.replies = [sse_reply("Sure! This question is about the GDPR.")]
    out = tmp_path / "p.jsonl"
    run(cfg(), [item(1)], out, ep=ep(fake_api.url))
    (pred,) = read_jsonl(out, Prediction)
    assert pred.parsed is None and pred.raw_text.startswith("Sure!")


def test_unconstrained_flag(fake_api, tmp_path):
    fake_api.replies = [sse_reply(GOOD)]
    run(cfg(constrained=False), [item(1)], tmp_path / "a.jsonl", ep=ep(fake_api.url))
    run(cfg(), [item(1)], tmp_path / "b.jsonl", ep=ep(fake_api.url))
    sent = [r["json"] for r in completions(fake_api)]
    assert "response_format" not in sent[0] and "response_format" in sent[1]


def test_server_failure_aborts_instead_of_recording(fake_api, tmp_path):
    fake_api.replies = [Reply(status=503, body=b"{}")]
    out = tmp_path / "p.jsonl"
    with pytest.raises(EvalAborted, match="d-1"):
        run(cfg(), [item(1)], out, ep=ep(fake_api.url))
    assert read_jsonl(out, Prediction) == []


def test_manifest_written(fake_api, tmp_path):
    fake_api.replies = [sse_reply(GOOD)]
    out = tmp_path / "p.jsonl"
    run(cfg(), [item(1)], out, ep=ep(fake_api.url))
    m = json.loads((tmp_path / "p.manifest.json").read_text(encoding="utf-8"))
    assert m["stage"] == "eval-run" and m["extra"]["config"]["name"] == "t"
    assert "other_gpu_processes" in m["extra"]


def test_load_config_from_repo():
    from sbl.paths import REPO_ROOT

    for path in sorted((REPO_ROOT / "configs" / "eval").glob("*.yaml")):
        c = load_config(path)
        assert c.name == path.stem


def test_test_split_requires_final(tmp_path):
    from sbl.paths import REPO_ROOT

    config = REPO_ROOT / "configs" / "eval" / "small-qwen3.5-2b-fewshot.yaml"
    args = ["eval", "run", "--config", str(config), "--split", "test", "--out", str(tmp_path / "o")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert "--final" in result.stdout


def test_dev_split_reads_both_dev_files(tmp_path, monkeypatch):
    from sbl.evaluate import run as run_mod

    write_jsonl(tmp_path / "dev_public.v1.jsonl", [item(1)])
    write_jsonl(tmp_path / "dev_synth.v1.jsonl", [item(2)])
    monkeypatch.setattr(run_mod, "DEVSET_DIR", tmp_path)
    assert [it.id for it in run_mod.load_split("dev")] == ["d-1", "d-2"]
