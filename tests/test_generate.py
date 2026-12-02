import json
import subprocess
from collections import Counter

import pytest
from fake_api import Reply, sse_reply

from sbl import llm
from sbl.data import Item, read_jsonl, write_jsonl
from sbl.freeze import NotFrozen, freeze
from sbl.generate import (
    TARGET_MIX,
    Cell,
    build_messages,
    generate,
    parse_examples,
    plan_cells,
)
from sbl.llm import Endpoint, QuotaExhausted
from sbl.schema import RouterOutput, rule_violations
from sbl.sources.legal import Provision

TEST_TEXT = "Il mio comune usa un algoritmo per assegnare i posti negli asili nido, è legale?"


def prov(act="ai_act", ref="art_26", lang="it", text="Testo della norma."):
    return Provision(act=act, ref=ref, lang=lang, title=f"Titolo {ref}", text=text, source_url="u")


PROVISIONS = [
    prov(act, ref, lang)
    for act in ("ai_act", "gdpr", "nis2")
    for ref in ("art_5", "art_26", "annex_iii")
    for lang in ("it", "en")
] + [prov("it_ai_law", "art_11", "it")]


def ep(url: str) -> Endpoint:
    return Endpoint(
        name="fake-gen",
        base_url=url,
        model="m",
        api_key_env=None,
        supports_json_schema=True,
        local=True,
    )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def frozen(tmp_path):
    """A committed, frozen test set holding TEST_TEXT; returns its testset dir."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "user.name", "test")
    git(tmp_path, "config", "core.autocrlf", "false")
    gold = RouterOutput(intent="qa", acts=["ai_act"], complexity="simple", search_query="q")
    item = Item(id="a-001", text=TEST_TEXT, lang="it", origin="author", source="author", gold=gold)
    write_jsonl(tmp_path / "testset" / "test.v1.jsonl", [item])
    write_jsonl(tmp_path / "devset" / "dev_public.v1.jsonl", [])
    freeze(tmp_path / "testset")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "freeze")
    return tmp_path / "testset"


def completions(api) -> list[dict]:
    return [r for r in api.requests if r["path"].endswith("/chat/completions")]


def example_for(cell: Cell, i: int) -> dict:
    return {
        "text": (
            f"Questo è il messaggio sintetico numero {i} per la prova"
            if cell.lang == "it"
            else f"This is the synthetic message number {i} for the test"
        ),
        "intent": cell.intent,
        "acts": list(cell.acts),
        "complexity": cell.complexity,
        "search_query": "" if cell.intent == "out_of_scope" else f"query {i}",
    }


def in_call_order(cells: list[Cell]) -> list[Cell]:
    """generate() asks for one language at a time."""
    return sorted(cells, key=lambda c: c.lang)


def reply_for(cells: list[Cell], start: int = 0, broken: set[int] = frozenset()) -> Reply:
    rows = []
    for i, cell in enumerate(cells):
        row = example_for(cell, start + i)
        if i in broken:
            row["acts"] = ["gdpr"] if cell.intent == "out_of_scope" else []
        rows.append(row)
    return sse_reply(json.dumps({"messages": rows}, ensure_ascii=False))


def test_plan_cells_mix():
    cells = plan_cells(1000, seed=1)
    assert len(cells) == 1000

    def share(pred, pool):
        pool = list(pool)
        return sum(1 for c in pool if pred(c)) / len(pool)

    for lang, p in TARGET_MIX["lang"].items():
        assert abs(share(lambda c, x=lang: c.lang == x, cells) - p) <= 0.03
    for intent, p in TARGET_MIX["intent"].items():
        assert abs(share(lambda c, x=intent: c.intent == x, cells) - p) <= 0.03
    qa = [c for c in cells if c.intent == "qa"]
    for cx, p in TARGET_MIX["qa_complexity"].items():
        assert abs(share(lambda c, x=cx: c.complexity == x, qa) - p) <= 0.03
    for style, p in TARGET_MIX["style"].items():
        assert abs(share(lambda c, x=style: c.style == x, cells) - p) <= 0.03
    assert all(c.style != "missing_facts" or c.intent == "assessment" for c in cells)
    for c in cells:
        dummy = RouterOutput(
            intent=c.intent,
            acts=c.acts,
            complexity=c.complexity,
            search_query="" if c.intent == "out_of_scope" else "q",
        )
        assert rule_violations(dummy) == [], c


def test_plan_cells_deterministic():
    assert plan_cells(50, seed=3) == plan_cells(50, seed=3)
    assert plan_cells(50, seed=3) != plan_cells(50, seed=4)


def test_build_messages_uses_provisions_of_the_cell():
    cells = [c for c in plan_cells(200, seed=2) if c.intent == "qa" and c.acts == ["gdpr"]][:2]
    msgs = build_messages(cells, PROVISIONS)
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    user = msgs[1]["content"]
    assert "gdpr" in user and "Titolo" in user
    assert user.count("\n1.") == 1 and "\n2." in user


def test_parse_examples():
    text = '```json\n{"messages": [{"text": "a", "intent": "qa"}]}\n```'
    assert parse_examples(text) == [{"text": "a", "intent": "qa"}]
    assert parse_examples("nonsense") is None
    assert parse_examples('{"messages": "x"}') is None


def test_generate_refuses_when_not_frozen(fake_api, tmp_path):
    (tmp_path / "testset").mkdir()
    with pytest.raises(NotFrozen):
        generate(
            ep(fake_api.url),
            plan_cells(5, 1),
            PROVISIONS,
            tmp_path / "out.jsonl",
            testset_dir=tmp_path / "testset",
        )
    assert completions(fake_api) == []


def test_messages_never_contain_test_text(fake_api, frozen, tmp_path):
    leaky = PROVISIONS + [prov("ai_act", "art_6", "it", text=f"Domanda: {TEST_TEXT}")]
    cells = [
        Cell(i=0, lang="it", intent="qa", acts=["ai_act"], complexity="simple", style="formal")
    ]
    # force the leaky provision to be the only ai_act/it one
    only = [p for p in leaky if not (p.act == "ai_act" and p.lang == "it")] + leaky[-1:]
    with pytest.raises(ValueError, match="test or dev"):
        generate(ep(fake_api.url), cells, only, tmp_path / "out.jsonl", testset_dir=frozen)
    assert completions(fake_api) == []


def test_generate_resumes(fake_api, frozen, tmp_path):
    cells = plan_cells(20, seed=5)
    out = tmp_path / "out.jsonl"
    fake_api.replies = [
        reply_for(in_call_order(cells)[:10]),
        Reply(status=429, body=b'{"error": "quota"}'),
    ]
    with pytest.raises(QuotaExhausted):
        generate(ep(fake_api.url), cells, PROVISIONS, out, per_call=10, testset_dir=frozen)
    assert len(read_jsonl(out, Item)) == 10

    fake_api.requests.clear()
    fake_api.replies = [reply_for(in_call_order(cells)[10:], start=10)]
    generate(ep(fake_api.url), cells, PROVISIONS, out, per_call=10, testset_dir=frozen)
    items = read_jsonl(out, Item)
    assert len(items) == 20 and len({it.id for it in items}) == 20
    assert len(completions(fake_api)) == 1
    asked = completions(fake_api)[0]["json"]["messages"][1]["content"]
    assert asked.count("\n") > 0 and "10." in asked and "11." not in asked
    assert all(it.origin == "synthetic" and it.source == "fake-gen" for it in items)
    assert all(it.id.startswith("syn-fake-gen-") for it in items)


def test_generate_drops_rule_violations_and_mismatches(fake_api, frozen, tmp_path):
    cells = plan_cells(10, seed=6)
    out = tmp_path / "out.jsonl"
    fake_api.replies = [reply_for(in_call_order(cells), broken={0, 1})]
    generate(ep(fake_api.url), cells, PROVISIONS, out, per_call=10, testset_dir=frozen)
    assert len(read_jsonl(out, Item)) == 8
    manifest = json.loads((tmp_path / "out.manifest.json").read_text(encoding="utf-8"))
    dropped = manifest["extra"]["dropped"]
    assert sum(dropped.values()) == 2
    assert manifest["extra"]["generated"] == 8
    assert manifest["extra"]["generator"]["model"] == "m"


def test_generate_drops_exact_duplicates(fake_api, frozen, tmp_path):
    cells = plan_cells(4, seed=7)
    rows = [example_for(c, 0) for c in in_call_order(cells)]  # same text for all four
    for c, r in zip(in_call_order(cells), rows, strict=True):
        r["text"] = "GDPR NIS2 ok?"  # no stopwords: any language
        assert c.intent == r["intent"]
    fake_api.replies = [sse_reply(json.dumps({"messages": rows}))]
    generate(
        ep(fake_api.url), cells, PROVISIONS, tmp_path / "o.jsonl", per_call=4, testset_dir=frozen
    )
    items = read_jsonl(tmp_path / "o.jsonl", Item)
    assert len(items) == 1
    m = json.loads((tmp_path / "o.manifest.json").read_text(encoding="utf-8"))
    assert Counter(m["extra"]["dropped"])["duplicate"] == 3


def test_wrong_language_dropped_unless_mixed():
    from sbl.generate import _judge_row

    cell = Cell(i=0, lang="it", intent="qa", acts=["gdpr"], complexity="simple", style="informal")
    row = {
        "text": "hey, what do I have to tell my users when I collect their data for the app?",
        "intent": "qa",
        "acts": ["gdpr"],
        "complexity": "simple",
        "search_query": "information to be provided",
    }
    assert _judge_row(cell, row) == (None, "wrong_language")
    mixed = cell.model_copy(update={"style": "mixed_language"})
    assert _judge_row(mixed, row)[1] is None
    row["text"] = "ciao, cosa devo dire agli utenti quando raccolgo i loro dati per la app?"
    assert _judge_row(cell, row)[1] is None
