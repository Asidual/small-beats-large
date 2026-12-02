import json

from sbl.manifest import sha256_file, write_manifest


def test_manifest_hashes(tmp_path):
    inp = tmp_path / "in.txt"
    inp.write_text("input", encoding="utf-8")
    out = tmp_path / "out.txt"
    out.write_text("output", encoding="utf-8")
    path = write_manifest(tmp_path, "testset", [inp], [out], {"note": "è"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "manifest.json"
    assert data["stage"] == "testset"
    assert data["outputs"][0]["sha256"] == sha256_file(out)
    assert data["inputs"][0]["sha256"] == sha256_file(inp)
    assert data["extra"] == {"note": "è"}
    assert {"timestamp_utc", "git_commit", "git_dirty", "python"} <= set(data)


def test_sha256_known_value(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_paths_are_portable(tmp_path, monkeypatch):
    from sbl.manifest import portable_path
    from sbl.paths import REPO_ROOT

    monkeypatch.setenv("SBL_HOME", str(tmp_path / "home"))
    assert portable_path(REPO_ROOT / "data" / "x.jsonl") == "data/x.jsonl"
    assert portable_path(tmp_path / "home" / "raw" / "a.html") == "$SBL_HOME/raw/a.html"
    assert portable_path(tmp_path / "elsewhere" / "b.txt") == "b.txt"


def test_default_home_inside_repo_is_still_sbl_home(monkeypatch):
    from sbl.manifest import portable_path
    from sbl.paths import REPO_ROOT

    monkeypatch.delenv("SBL_HOME", raising=False)
    assert portable_path(REPO_ROOT / ".sbl" / "raw" / "a.html") == "$SBL_HOME/raw/a.html"
