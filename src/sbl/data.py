"""Items (test, dev and synthetic examples) and UTF-8-safe JSONL/YAML I/O.

All files are written UTF-8 without BOM and with LF line endings, on every platform.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from sbl.schema import RouterOutput

Lang = Literal["it", "en"]
Origin = Literal["public_qa", "author", "synthetic"]


class Item(BaseModel):
    id: str
    text: str
    lang: Lang
    origin: Origin
    source: str
    source_url: str | None = None
    reworded: bool = False
    gold: RouterOutput
    contested: bool = False
    relevant_provisions: list[str] = []
    notes: str = ""


def _open_write(path: Path, mode: str = "w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open(mode, encoding="utf-8", newline="\n")


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    """Read one model per line; a missing file reads as empty."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    with _open_write(path) as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def append_jsonl(path: Path, row: BaseModel) -> None:
    with _open_write(path, "a") as f:
        f.write(row.model_dump_json() + "\n")


def read_yaml_list(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or []


def write_yaml_list(path: Path, rows: list[dict]) -> None:
    with _open_write(path) as f:
        yaml.safe_dump(rows, f, allow_unicode=True, sort_keys=False, width=100)
