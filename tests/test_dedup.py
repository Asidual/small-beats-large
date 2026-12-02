import json

import pytest

from sbl import dedup
from sbl.data import Item, read_jsonl, write_jsonl
from sbl.dedup import char_ngram_jaccard, find_near_duplicates, normalise, run
from sbl.llm import Endpoint
from sbl.schema import RouterOutput

GOLD = RouterOutput(intent="qa", acts=["gdpr"], complexity="simple", search_query="q")


def item(id_: str, text: str, origin: str = "synthetic") -> Item:
    return Item(id=id_, text=text, lang="it", origin=origin, source="s", gold=GOLD)


EMBED_EP = Endpoint(
    name="e",
    base_url="http://127.0.0.1:9/v1",
    model="m",
    api_key_env=None,
    supports_json_schema=False,
    local=True,
)


def test_jaccard_identical():
    assert char_ngram_jaccard("Il GDPR si applica?", "il  gdpr si applica?") == 1.0


def test_jaccard_disjoint():
    assert char_ngram_jaccard("aaaaaaa", "bbbbbbb") == 0.0


def test_jaccard_short_texts():
    assert char_ngram_jaccard("ok", "ok") == 1.0
    assert char_ngram_jaccard("ok", "no") == 0.0


def test_accent_insensitive():
    assert normalise("Perché") == normalise("perche")


def test_flags_ngram_copy():
    refs = [
        item(
            "t-1", "Il mio comune usa un algoritmo per assegnare i posti negli asili nido", "author"
        )
    ]
    cands = [
        item("s-1", "Il mio comune usa un algoritmo per assegnare i posti negli asili nido?"),
        item("s-2", "Quali obblighi ha un fornitore di modelli di IA per finalità generali?"),
    ]
    pairs = find_near_duplicates(cands, refs, embed_ep=None)
    assert [(p.cand, p.ref, p.method) for p in pairs] == [("s-1", "t-1", "ngram")]
    assert pairs[0].score > 0.9


def test_flags_paraphrase_by_embedding(monkeypatch):
    refs = [
        item("t-1", "Il comune assegna i posti all'asilo con un algoritmo: è lecito?", "author")
    ]
    cands = [
        item("s-1", "Un ente locale decide le iscrizioni ai nidi tramite software, si può fare?"),
        item("s-2", "Quali obblighi ha un fornitore di modelli di IA per finalità generali?"),
    ]
    vectors = {refs[0].text: [1.0, 0.0], cands[0].text: [0.99, 0.05], cands[1].text: [0.0, 1.0]}
    monkeypatch.setattr(dedup, "embed", lambda ep, texts: [vectors[t] for t in texts])
    pairs = find_near_duplicates(cands, refs, embed_ep=EMBED_EP)
    assert [(p.cand, p.ref, p.method) for p in pairs] == [("s-1", "t-1", "embedding")]


def test_no_embed_endpoint(monkeypatch):
    def boom(ep, texts):
        raise AssertionError("embed must not be called")

    monkeypatch.setattr(dedup, "embed", boom)
    refs = [item("t-1", "testo di riferimento abbastanza lungo", "author")]
    assert find_near_duplicates([item("s-1", "altro testo diverso")], refs, embed_ep=None) == []


def test_ngram_wins_over_embedding(monkeypatch):
    text = "Il mio comune usa un algoritmo per assegnare i posti negli asili nido"
    monkeypatch.setattr(dedup, "embed", lambda ep, texts: [[1.0, 0.0] for _ in texts])
    pairs = find_near_duplicates([item("s-1", text)], [item("t-1", text, "author")], EMBED_EP)
    assert [p.method for p in pairs] == ["ngram"]


def test_run_writes_kept_items_and_report(tmp_path):
    refs_path = tmp_path / "test.jsonl"
    cands_path = tmp_path / "cands.jsonl"
    text = "Il mio comune usa un algoritmo per assegnare i posti negli asili nido"
    write_jsonl(refs_path, [item("t-1", text, "author")])
    write_jsonl(
        cands_path, [item("s-1", text + "?"), item("s-2", "Cosa dice la NIS2 sugli incidenti?")]
    )
    out = tmp_path / "clean.jsonl"
    report = run(cands_path, [refs_path], out, embed_ep=None)
    assert [it.id for it in read_jsonl(out, Item)] == ["s-2"]
    saved = json.loads((tmp_path / "clean.dedup_report.json").read_text(encoding="utf-8"))
    assert saved["counts"] == {"candidates": 2, "flagged": 1, "kept": 1, "ngram": 1, "embedding": 0}
    assert saved["pairs"][0]["cand"] == "s-1" and saved["pairs"][0]["ref"] == "t-1"
    assert report == saved


def test_run_refuses_missing_refs(tmp_path):
    write_jsonl(tmp_path / "c.jsonl", [item("s-1", "x")])
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "c.jsonl", [tmp_path / "nope.jsonl"], tmp_path / "o.jsonl", embed_ep=None)
