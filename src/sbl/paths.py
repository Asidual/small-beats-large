"""Filesystem locations shared by all stages."""

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

DEFAULT_SBL_HOME = REPO_ROOT / ".sbl"  # git-ignored


def sbl_home() -> Path:
    """Root for large local files (models, caches, raw downloads); env SBL_HOME overrides."""
    value = os.environ.get("SBL_HOME")
    return Path(value) if value else DEFAULT_SBL_HOME
