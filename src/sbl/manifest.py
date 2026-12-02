"""Stage manifests: what went in, what came out, and with which code."""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from sbl.paths import REPO_ROOT, sbl_home


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def portable_path(path: Path) -> str:
    """A path that means the same on any machine: repo-relative, `$SBL_HOME/...`, or the name.

    Absolute paths would carry the local user name and break when the repository moves.
    """
    path = path.resolve()
    for root, prefix in ((sbl_home().resolve(), "$SBL_HOME/"), (REPO_ROOT, "")):
        try:
            return prefix + path.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return path.name


def _describe(paths: list[Path]) -> list[dict]:
    return [
        {"path": portable_path(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in paths
    ]


def write_manifest(
    out_dir: Path,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
    extra: dict,
    name: str = "manifest.json",
) -> Path:
    status = _git("status", "--porcelain")
    data = {
        "stage": stage,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "inputs": _describe(inputs),
        "outputs": _describe(outputs),
        "extra": extra,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path
