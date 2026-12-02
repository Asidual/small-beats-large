import itertools

import pytest

from sbl.data import Item, read_jsonl
from sbl.devset import FewShotError, build, select
from sbl.schema import RouterOutput


def make(i: int, lang: str, intent: str, acts: list[str], complexity: str, style: str) -> Item:
    gold = RouterOutput(
        intent=intent,
        acts=acts,
        complexity=complexity,
        search_query="" if intent == "out_of_scope" else "q",
    )
    return Item(
        id=f"syn-x-{i:04d}",
        text=f"messaggio {i} {lang} {intent}",
        lang=lang,
        origin="synthetic",
        source="x",
        gold=gold,
        notes=f"style={style}; anchor=none",
    )


SHAPES = [
    ("qa", ["ai_act"], "simple"),
    ("qa", ["gdpr"], "simple"),
    ("qa", ["nis2"], "simple"),
    ("qa", ["it_ai_law"], "simple"),
    ("qa", ["ai_act", "gdpr"], "multi_hop"),
    ("assessment", ["ai_act"], "multi_hop"),
    ("assessment", ["ai_act", "gdpr"], "multi_hop"),
    ("out_of_scope", [], "simple"),
]
STYLES = ["formal", "informal", "typo"]


def pool(n_per_shape: int = 6) -> list[Item]:
    items, i = [], 0
    for (intent, acts, cx), lang in itertools.product(SHAPES, ["it", "en"]):
        for k in range(n_per_shape):
            items.append(make(i, lang, intent, acts, cx, STYLES[k % 3]))
            i += 1
    return items


def test_disjoint_and_sizes():
    dev, shots = select(pool(), n_dev=60, n_fewshot=10, seed=13)
    assert len(dev) == 60 and len(shots) == 10
    assert not {it.id for it in dev} & {it.id for it in shots}


def test_fewshot_coverage():
    _, shots = select(pool(), seed=13)
    assert {it.gold.intent for it in shots} == {"qa", "assessment", "out_of_scope"}
    assert {it.lang for it in shots} == {"it", "en"}
    assert any(it.gold.intent == "qa" and it.gold.complexity == "multi_hop" for it in shots)
    assert {a for it in shots for a in it.gold.acts} == {"ai_act", "gdpr", "nis2", "it_ai_law"}
    assert len({it.notes for it in shots}) > 1  # more than one style


def test_dev_stratified():
    p = pool()
    dev, shots = select(p, n_dev=60, seed=13)
    rest = [it for it in p if it.id not in {s.id for s in shots}]
    for lang, intent in itertools.product(["it", "en"], ["qa", "assessment", "out_of_scope"]):
        share = sum((it.lang, it.gold.intent) == (lang, intent) for it in rest) / len(rest)
        got = sum((it.lang, it.gold.intent) == (lang, intent) for it in dev)
        assert abs(got - share * 60) <= 1, (lang, intent)


def test_deterministic():
    assert select(pool(), seed=5) == select(pool(), seed=5)
    assert select(pool(), seed=5) != select(pool(), seed=6)


def test_missing_coverage_fails():
    only_qa = [it for it in pool() if it.gold.intent == "qa"]
    with pytest.raises(FewShotError, match="out_of_scope"):
        select(only_qa, n_dev=10)


def test_build_writes_files_once(tmp_path):
    from sbl.data import write_jsonl

    src = tmp_path / "pool.jsonl"
    write_jsonl(src, pool())
    dev_path, shots_path = tmp_path / "dev_synth.v1.jsonl", tmp_path / "fewshot.v1.jsonl"
    report = build([src], dev_path, shots_path, n_dev=60, n_fewshot=10)
    assert report["dev"] == 60 and report["fewshot"] == 10
    assert len(read_jsonl(dev_path, Item)) == 60 and len(read_jsonl(shots_path, Item)) == 10
    with pytest.raises(FileExistsError):
        build([src], dev_path, shots_path)
