from pathlib import Path

from typer.testing import CliRunner

from sbl.cli import app
from sbl.paths import sbl_home


def test_help_lists_version():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "sbl 0.1.0" in result.stdout


def test_sbl_home_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SBL_HOME", str(tmp_path))
    assert sbl_home() == Path(tmp_path)


def test_sbl_home_default(monkeypatch):
    monkeypatch.delenv("SBL_HOME", raising=False)
    assert sbl_home() == Path("E:/sbl")
