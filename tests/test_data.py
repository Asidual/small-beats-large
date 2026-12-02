from sbl.data import Item, append_jsonl, read_jsonl, read_yaml_list, write_jsonl, write_yaml_list
from sbl.schema import RouterOutput

TEXT = "È obbligatoria la FRIA perché il sistema è «ad alto rischio»?"


def make_item(i: int = 1, text: str = TEXT) -> Item:
    return Item(
        id=f"a-{i:03d}",
        text=text,
        lang="it",
        origin="author",
        source="author",
        gold=RouterOutput(
            intent="qa",
            acts=["ai_act"],
            complexity="multi_hop",
            search_query="valutazione d'impatto",
        ),
    )


def test_jsonl_roundtrip_italian(tmp_path):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, [make_item()])
    assert read_jsonl(path, Item) == [make_item()]
    raw = path.read_bytes()
    assert raw[:3] != b"\xef\xbb\xbf"
    assert b"\r\n" not in raw
    assert "perché".encode() in raw


def test_yaml_roundtrip_italian(tmp_path):
    path = tmp_path / "items.yaml"
    rows = [make_item().model_dump(mode="json")]
    write_yaml_list(path, rows)
    assert read_yaml_list(path) == rows
    raw = path.read_bytes()
    assert "perché".encode() in raw
    assert b"\xe9" not in raw and b"\xe9" not in raw
    assert raw[:3] != b"\xef\xbb\xbf"


def test_append_jsonl(tmp_path):
    path = tmp_path / "sub" / "items.jsonl"
    append_jsonl(path, make_item(1))
    append_jsonl(path, make_item(2))
    assert [it.id for it in read_jsonl(path, Item)] == ["a-001", "a-002"]


def test_read_jsonl_missing_file_is_empty(tmp_path):
    assert read_jsonl(tmp_path / "nope.jsonl", Item) == []


def test_item_defaults():
    it = make_item()
    assert it.contested is False and it.relevant_provisions == [] and it.reworded is False
