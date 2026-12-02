import pytest

from sbl.data import Item, read_jsonl, write_yaml_list
from sbl.testset import BuildError, build, check


def pub(i: int, lang: str = "en", intent: str = "qa", reviewed: bool = True, **kw) -> dict:
    row = {
        "id": f"src-{lang}-{i:04d}",
        "text": f"Public question number {i} in {lang}?",
        "original_question": f"Public question number {i} in {lang}?",
        "lang": lang,
        "source": "src",
        "source_url": "https://example.org/faq",
        "pair_key": f"src:0:{i}",
        "reworded": False,
        "intent": intent,
        "acts": [] if intent == "out_of_scope" else ["ai_act"],
        "complexity": "multi_hop" if intent == "assessment" else "simple",
        "search_query": "" if intent == "out_of_scope" else "query",
        "contested": False,
        "relevant_provisions": [],
        "notes": "",
        "reviewed": reviewed,
    }
    row.update(kw)
    return row


def auth(i: int, lang: str = "it", **kw) -> dict:
    row = {
        "id": f"a-{i:03d}",
        "text": f"Domanda scritta a mano numero {i}?",
        "lang": lang,
        "intent": "qa",
        "acts": ["gdpr"],
        "complexity": "simple",
        "search_query": "q",
        "contested": False,
        "relevant_provisions": [],
        "notes": "",
    }
    row.update(kw)
    return row


def files(tmp_path, public: list[dict], author: list[dict]):
    p, a = tmp_path / "public_review.yaml", tmp_path / "author_items.yaml"
    write_yaml_list(p, public)
    write_yaml_list(a, author)
    return p, a


def balanced_public(n: int = 100) -> list[dict]:
    intents = ["qa", "qa", "qa", "assessment", "out_of_scope"]
    return [pub(i, "it" if i % 2 else "en", intents[i % 5]) for i in range(n)]


def test_rule_violation_named(tmp_path):
    p, a = files(tmp_path, [], [auth(7, intent="out_of_scope", acts=["gdpr"], search_query="")])
    problems = check(p, a)
    assert any("a-007" in x and "out_of_scope requires empty acts" in x for x in problems)


def test_schema_error_named(tmp_path):
    p, a = files(tmp_path, [pub(1, intent=None)], [auth(1, lang="fr")])
    problems = check(p, a)
    assert any("src-en-0001" in x for x in problems)
    assert any("a-001" in x and "lang" in x for x in problems)


def test_unreviewed_public_rows_skipped(tmp_path):
    p, a = files(tmp_path, balanced_public() + [pub(500, reviewed=False, intent=None)], [auth(1)])
    assert check(p, a) == []
    report = build(p, a, tmp_path / "data", dev_public_n=40)
    assert report["skipped_unreviewed"] == 1
    test = read_jsonl(tmp_path / "data" / "testset" / "test.v1.jsonl", Item)
    assert "src-en-0500" not in {it.id for it in test}


def test_duplicate_ids_rejected(tmp_path):
    p, a = files(tmp_path, [], [auth(1), auth(1, text="Another text?")])
    assert any("a-001" in x and "duplicate id" in x for x in check(p, a))


def test_duplicate_text_rejected(tmp_path):
    p, a = files(tmp_path, [], [auth(1, text="Same  text?"), auth(2, text="same text?")])
    assert any("a-002" in x and "duplicate text" in x for x in check(p, a))


def test_same_pair_twice_rejected(tmp_path):
    rows = [pub(1, "en"), pub(1, "it", text="Domanda pubblica uno?")]
    p, a = files(tmp_path, rows, [])
    assert any("src-it-0001" in x and "pair" in x for x in check(p, a))


def test_split(tmp_path):
    p, a = files(tmp_path, balanced_public(100), [auth(i) for i in range(10)])
    build(p, a, tmp_path / "data", dev_public_n=40, seed=13)
    test = read_jsonl(tmp_path / "data" / "testset" / "test.v1.jsonl", Item)
    dev = read_jsonl(tmp_path / "data" / "devset" / "dev_public.v1.jsonl", Item)
    assert len(dev) == 40 and len(test) == 70
    assert not {it.id for it in dev} & {it.id for it in test}
    assert all(it.origin == "public_qa" for it in dev)
    assert sum(it.origin == "author" for it in test) == 10
    # stratified: each (lang, intent) cell of the public pool keeps its share within one item
    for lang in ("it", "en"):
        for intent in ("qa", "assessment", "out_of_scope"):
            pool = sum(
                1 for r in balanced_public(100) if (r["lang"], r["intent"]) == (lang, intent)
            )
            got = sum(1 for it in dev if (it.lang, it.gold.intent) == (lang, intent))
            assert abs(got - pool * 0.4) <= 1


def test_contested_never_in_dev(tmp_path):
    rows = balanced_public(60)
    for r in rows[:30]:
        r["contested"] = True
    p, a = files(tmp_path, rows, [])
    build(p, a, tmp_path / "data", dev_public_n=20)
    dev = read_jsonl(tmp_path / "data" / "devset" / "dev_public.v1.jsonl", Item)
    assert not any(it.contested for it in dev)


def test_cells_report(tmp_path):
    p, a = files(tmp_path, balanced_public(50), [auth(1)])
    build(p, a, tmp_path / "data", dev_public_n=10)
    cells = (tmp_path / "data" / "testset" / "cells.md").read_text(encoding="utf-8")
    assert "| it | qa |" in cells and "| en | out_of_scope |" in cells
    assert "| gdpr |" in cells and "| ai_act |" in cells


def test_build_fails_on_problems(tmp_path):
    p, a = files(tmp_path, [], [auth(1, intent="assessment", acts=["gdpr"])])
    with pytest.raises(BuildError) as err:
        build(p, a, tmp_path / "data")
    assert err.value.problems
    assert not (tmp_path / "data" / "testset" / "test.v1.jsonl").exists()


def test_build_is_deterministic(tmp_path):
    p, a = files(tmp_path, balanced_public(80), [])
    build(p, a, tmp_path / "d1", dev_public_n=30, seed=3)
    build(p, a, tmp_path / "d2", dev_public_n=30, seed=3)
    one = (tmp_path / "d1" / "devset" / "dev_public.v1.jsonl").read_bytes()
    two = (tmp_path / "d2" / "devset" / "dev_public.v1.jsonl").read_bytes()
    assert one == two


def test_build_refuses_when_frozen(tmp_path):
    p, a = files(tmp_path, balanced_public(50), [])
    build(p, a, tmp_path / "data", dev_public_n=10)
    (tmp_path / "data" / "testset" / "FROZEN").write_text("x\n", encoding="utf-8")
    before = (tmp_path / "data" / "testset" / "test.v1.jsonl").read_bytes()
    with pytest.raises(BuildError, match="frozen"):
        build(p, a, tmp_path / "data", dev_public_n=12)
    assert (tmp_path / "data" / "testset" / "test.v1.jsonl").read_bytes() == before
