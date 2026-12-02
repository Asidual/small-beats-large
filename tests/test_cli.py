from pathlib import Path

from typer.testing import CliRunner

from sbl.cli import app
from sbl.paths import REPO_ROOT, sbl_home


def test_help_lists_version():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "sbl 0.1.0" in result.stdout


def test_sbl_home_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SBL_HOME", str(tmp_path))
    assert sbl_home() == Path(tmp_path)


def test_sbl_home_default(monkeypatch):
    monkeypatch.delenv("SBL_HOME", raising=False)
    assert sbl_home() == REPO_ROOT / ".sbl"


def test_testset_check_cli(tmp_path):
    from sbl.data import write_yaml_list

    pub, auth = tmp_path / "p.yaml", tmp_path / "a.yaml"
    write_yaml_list(pub, [])
    row = {
        "id": "a-001",
        "text": "Ciao?",
        "lang": "it",
        "intent": "out_of_scope",
        "acts": ["gdpr"],
        "complexity": "simple",
        "search_query": "",
    }
    write_yaml_list(auth, [row])
    args = ["testset", "check", "--public", str(pub), "--author", str(auth)]
    bad = CliRunner().invoke(app, args)
    assert bad.exit_code == 1
    assert "a-001: out_of_scope requires empty acts" in bad.stdout
    row["acts"] = []
    write_yaml_list(auth, [row])
    ok = CliRunner().invoke(app, args)
    assert ok.exit_code == 0
    assert "no problems" in ok.stdout


def test_dedup_cli(tmp_path):
    from sbl.data import Item, write_jsonl
    from sbl.schema import RouterOutput

    gold = RouterOutput(intent="qa", acts=["gdpr"], complexity="simple", search_query="q")
    text = "Il mio comune usa un algoritmo per assegnare i posti negli asili nido"

    def item(i, t):
        return Item(id=i, text=t, lang="it", origin="synthetic", source="s", gold=gold)

    write_jsonl(tmp_path / "ref.jsonl", [item("t-1", text)])
    write_jsonl(tmp_path / "c.jsonl", [item("s-1", text), item("s-2", "NIS2 e incidenti?")])
    args = ["dedup", "--cands", str(tmp_path / "c.jsonl"), "--out", str(tmp_path / "o.jsonl")]
    args += ["--refs", str(tmp_path / "ref.jsonl")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.stdout
    assert "flagged=1" in result.stdout and "kept=1" in result.stdout
    assert "embedding check skipped" in result.stdout


def test_devset_cli_reports_missing_coverage(tmp_path):
    from sbl.data import Item, write_jsonl
    from sbl.schema import RouterOutput

    gold = RouterOutput(intent="qa", acts=["gdpr"], complexity="simple", search_query="q")
    items = [
        Item(id=f"s-{i}", text=f"t {i}", lang="it", origin="synthetic", source="s", gold=gold)
        for i in range(30)
    ]
    write_jsonl(tmp_path / "pool.jsonl", items)
    args = ["devset", "build", "--pool", str(tmp_path / "pool.jsonl"), "--n-dev", "5"]
    args += ["--dev-out", str(tmp_path / "d.jsonl"), "--fewshot-out", str(tmp_path / "f.jsonl")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "no candidate for" in result.stdout and "assessment it" in result.stdout
    assert not (tmp_path / "d.jsonl").exists()
