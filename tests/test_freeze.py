import subprocess

import pytest

from sbl.freeze import NotFrozen, assert_frozen_and_committed, freeze


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "user.name", "test")
    git(tmp_path, "config", "core.autocrlf", "false")
    (tmp_path / "testset").mkdir()
    (tmp_path / "devset").mkdir()
    (tmp_path / "testset" / "test.v1.jsonl").write_text('{"id": "t1"}\n', encoding="utf-8")
    (tmp_path / "devset" / "dev_public.v1.jsonl").write_text('{"id": "d1"}\n', encoding="utf-8")
    return tmp_path


def commit_all(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "freeze")


def test_not_frozen(repo):
    with pytest.raises(NotFrozen, match="no FROZEN file"):
        assert_frozen_and_committed(repo / "testset")


def test_modified_after_freeze(repo):
    freeze(repo / "testset")
    commit_all(repo)
    (repo / "testset" / "test.v1.jsonl").write_text('{"id": "t2"}\n', encoding="utf-8")
    with pytest.raises(NotFrozen, match="hash mismatch"):
        assert_frozen_and_committed(repo / "testset")


def test_dev_modified_after_freeze(repo):
    freeze(repo / "testset")
    commit_all(repo)
    (repo / "devset" / "dev_public.v1.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(NotFrozen, match="hash mismatch"):
        assert_frozen_and_committed(repo / "testset")


def test_uncommitted(repo):
    freeze(repo / "testset")
    with pytest.raises(NotFrozen, match="not committed"):
        assert_frozen_and_committed(repo / "testset")


def test_ok(repo):
    digest = freeze(repo / "testset")
    commit_all(repo)
    assert_frozen_and_committed(repo / "testset")
    assert len(digest) == 64


def test_freeze_once(repo):
    freeze(repo / "testset")
    with pytest.raises(FileExistsError):
        freeze(repo / "testset")


def test_canary_committed():
    from sbl.freeze import CANARY_PATH, canary

    assert CANARY_PATH.exists()
    assert canary().startswith("SBL-CANARY ")
