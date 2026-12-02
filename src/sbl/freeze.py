"""Freeze guard for the test set (design, 5.3).

`freeze` records the sha256 of the test set and of the public dev set in `FROZEN`, once.
`assert_frozen_and_committed` is called by every stage that writes prompts or training data
(generation, training) and by the final test run: it fails unless the files are unchanged since
the freeze and committed to git, so the test set cannot drift after the comparison is set up.

`CANARY` holds a fixed string to put in published dataset cards, so a later model trained on
the published data can be spotted by asking it to complete the string.
"""

import hashlib
import subprocess
from pathlib import Path

from sbl.manifest import sha256_file
from sbl.paths import REPO_ROOT

TEST_NAME = "test.v1.jsonl"
DEV_REL = Path("..") / "devset" / "dev_public.v1.jsonl"
CANARY_PATH = REPO_ROOT / "data" / "testset" / "CANARY"

HEADER = (
    "# Frozen test set and public dev set. Do not edit these files: any change makes every\n"
    "# stage that checks the freeze stop. A new version is a new file name (test.v2.jsonl).\n"
)


class NotFrozen(Exception):
    pass


def _files(testset_dir: Path) -> list[tuple[str, Path]]:
    return [
        (TEST_NAME, testset_dir / TEST_NAME),
        (DEV_REL.as_posix(), testset_dir / DEV_REL),
    ]


def freeze(testset_dir: Path) -> str:
    """Write `FROZEN` with the hash of each file; return a digest of both. Never overwrites."""
    frozen = testset_dir / "FROZEN"
    if frozen.exists():
        raise FileExistsError(f"{frozen} exists: the test set is already frozen")
    lines = [f"{sha256_file(path)}  {name}" for name, path in _files(testset_dir)]
    with frozen.open("w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n".join(lines) + "\n")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def assert_frozen_and_committed(testset_dir: Path) -> None:
    frozen = testset_dir / "FROZEN"
    if not frozen.exists():
        raise NotFrozen(f"no FROZEN file in {testset_dir}; run `uv run sbl testset freeze`")
    recorded = {}
    for line in frozen.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            recorded[name] = digest
    paths = [frozen]
    for name, path in _files(testset_dir):
        if not path.exists() or recorded.get(name) != sha256_file(path):
            raise NotFrozen(f"hash mismatch for {name}: changed since the freeze")
        paths.append(path)
    rel = [str(p.resolve()) for p in paths]
    tracked = _git(testset_dir, "ls-files", "--error-unmatch", "--", *rel)
    dirty = _git(testset_dir, "status", "--porcelain", "--", *rel)
    if tracked.returncode != 0 or dirty.returncode != 0 or dirty.stdout.strip():
        raise NotFrozen("frozen files are not committed (or have uncommitted changes)")


def canary() -> str:
    return CANARY_PATH.read_text(encoding="utf-8").strip()
