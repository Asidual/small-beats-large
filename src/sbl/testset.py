"""Test set check and build from the author's labelling files (design, 5.1 and 5.3).

Inputs: `data/labelling/public_review.yaml` (pre-filled public questions, reviewed by the author)
and `data/labelling/author_items.yaml` (messages written by the author). Rows of the public file
left at `reviewed: false` are skipped.

Outputs: the held-out test set, the public part of the dev set (a stratified sample of public
items), a per-cell count table and manifests. Contested items never go to dev: they stay in the
test set, where they are reported separately. Translation pairs never cross splits, because
`check` allows at most one language version of each pair.
"""

import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from sbl.data import Item, read_yaml_list, write_jsonl
from sbl.manifest import write_manifest
from sbl.schema import rule_violations

TEST_FILE = Path("testset") / "test.v1.jsonl"
DEV_FILE = Path("devset") / "dev_public.v1.jsonl"
CELLS_FILE = Path("testset") / "cells.md"

GOLD_KEYS = ("intent", "acts", "complexity", "search_query")


class BuildError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(problems))
        self.problems = problems


def normalise(text: str) -> str:
    """Lower case, accents removed, whitespace collapsed: two texts equal here are duplicates."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


def _to_item(row: dict, origin: str) -> Item:
    data = {
        "id": row.get("id"),
        "text": row.get("text"),
        "lang": row.get("lang"),
        "origin": origin,
        "source": "author" if origin == "author" else row.get("source"),
        "source_url": None if origin == "author" else row.get("source_url"),
        "reworded": bool(row.get("reworded", False)),
        "gold": {k: row.get(k) for k in GOLD_KEYS},
        "contested": bool(row.get("contested", False)),
        "relevant_provisions": row.get("relevant_provisions") or [],
        "notes": row.get("notes") or "",
    }
    return Item.model_validate(data)


def _load(path: Path, label: str, problems: list[str]) -> list[dict]:
    if not path.exists():
        problems.append(f"{label}: file not found: {path}")
        return []
    try:
        rows = read_yaml_list(path)
    except Exception as e:  # yaml.YAMLError and friends: report, do not crash
        problems.append(f"{label}: cannot read YAML: {e}")
        return []
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        problems.append(f"{label}: expected a list of entries")
        return []
    return rows


def _collect(public_yaml: Path, author_yaml: Path) -> tuple[list[Item], list[str], int]:
    """Validate both files; return the valid items, the problems and the skipped count."""
    problems: list[str] = []
    rows = [(r, "public_qa") for r in _load(public_yaml, public_yaml.name, problems)]
    rows += [(r, "author") for r in _load(author_yaml, author_yaml.name, problems)]

    items: list[Item] = []
    skipped = 0
    seen_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    seen_pair: dict[str, str] = {}
    for n, (row, origin) in enumerate(rows, 1):
        rid = row.get("id")
        if origin == "public_qa" and row.get("reviewed") is not True:
            skipped += 1
            continue
        if not rid:
            problems.append(f"entry {n} ({origin}): missing id")
            continue
        if rid in seen_ids:
            problems.append(f"{rid}: duplicate id")
            continue
        seen_ids.add(rid)
        try:
            item = _to_item(row, origin)
        except ValidationError as e:
            for err in e.errors():
                where = ".".join(str(x) for x in err["loc"])
                problems.append(f"{rid}: {where}: {err['msg']}")
            continue
        bad = [f"{rid}: {v}" for v in rule_violations(item.gold)]
        if not item.text.strip():
            bad.append(f"{rid}: empty text")
        key = normalise(item.text)
        if key in seen_text:
            bad.append(f"{rid}: duplicate text (same as {seen_text[key]})")
        seen_text.setdefault(key, rid)
        pair = row.get("pair_key") if origin == "public_qa" else None
        if pair:
            if pair in seen_pair:
                bad.append(f"{rid}: pair {pair} already used by {seen_pair[pair]}")
            seen_pair.setdefault(pair, rid)
        if bad:
            problems.extend(bad)
            continue
        items.append(item)
    return items, problems, skipped


def check(public_yaml: Path, author_yaml: Path) -> list[str]:
    """Every problem in the labelling files, each prefixed with the item id."""
    return _collect(public_yaml, author_yaml)[1]


def stratified_sample(pool: list[Item], n: int, seed: int) -> list[Item]:
    """Pick n items keeping each (lang, intent) cell's share (largest-remainder rounding)."""
    cells: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for it in sorted(pool, key=lambda x: x.id):
        cells[(it.lang, it.gold.intent)].append(it)
    keys = sorted(cells)
    exact = {k: n * len(cells[k]) / len(pool) for k in keys}
    quota = {k: int(exact[k]) for k in keys}
    by_remainder = sorted(keys, key=lambda k: (-(exact[k] - quota[k]), k))
    for k in by_remainder[: n - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(seed)
    picked: list[Item] = []
    for k in keys:
        group = list(cells[k])
        rng.shuffle(group)
        picked += group[: quota[k]]
    return picked


def _table(title: str, header: list[str], counts: dict[tuple, tuple[int, int]]) -> list[str]:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " | test | dev |"]
    lines.append("|" + "---|" * (len(header) + 2))
    for key in sorted(counts):
        test_n, dev_n = counts[key]
        lines.append("| " + " | ".join(key) + f" | {test_n} | {dev_n} |")
    return lines + [""]


def cells_report(test: list[Item], dev: list[Item]) -> str:
    def count(keyf) -> dict[tuple, tuple[int, int]]:
        t, d = Counter(), Counter()
        for it in test:
            for k in keyf(it):
                t[k] += 1
        for it in dev:
            for k in keyf(it):
                d[k] += 1
        return {k: (t[k], d[k]) for k in set(t) | set(d)}

    lines = [
        "# Test set and public dev set: counts per cell",
        "",
        f"Test items: {len(test)}. Public dev items: {len(dev)}. Generated by"
        " `uv run sbl testset build`; do not edit by hand.",
        "",
        "These counts show how the labelled items spread over languages, intents, acts and"
        " complexity. They do not show label quality or how hard each item is.",
        "",
    ]
    lines += _table(
        "Language × intent", ["lang", "intent"], count(lambda i: [(i.lang, i.gold.intent)])
    )
    lines += _table(
        "Act (an item can name several)", ["act"], count(lambda i: [(a,) for a in i.gold.acts])
    )
    lines += _table("Complexity", ["complexity"], count(lambda i: [(i.gold.complexity,)]))
    lines += _table("Origin", ["origin"], count(lambda i: [(i.origin,)]))
    lines += _table("Contested", ["contested"], count(lambda i: [(str(i.contested).lower(),)]))
    return "\n".join(lines)


def build(
    public_yaml: Path, author_yaml: Path, out_dir: Path, dev_public_n: int = 40, seed: int = 13
) -> dict:
    """Write the test set, the public dev set and the cell report; raise BuildError on problems."""
    if (out_dir / TEST_FILE).with_name("FROZEN").exists():
        raise BuildError([f"{out_dir / TEST_FILE.parent} is frozen; a new version needs new files"])
    items, problems, skipped = _collect(public_yaml, author_yaml)
    eligible = [it for it in items if it.origin == "public_qa" and not it.contested]
    if not problems and len(eligible) < dev_public_n:
        problems.append(
            f"only {len(eligible)} reviewed, uncontested public items; dev needs {dev_public_n}"
        )
    if problems:
        raise BuildError(problems)

    dev = sorted(stratified_sample(eligible, dev_public_n, seed), key=lambda x: x.id)
    dev_ids = {it.id for it in dev}
    test = sorted((it for it in items if it.id not in dev_ids), key=lambda x: x.id)

    test_path, dev_path, cells_path = out_dir / TEST_FILE, out_dir / DEV_FILE, out_dir / CELLS_FILE
    write_jsonl(test_path, test)
    write_jsonl(dev_path, dev)
    cells_path.parent.mkdir(parents=True, exist_ok=True)
    cells_path.write_text(cells_report(test, dev), encoding="utf-8", newline="\n")

    report = {
        "test": len(test),
        "dev_public": len(dev),
        "skipped_unreviewed": skipped,
        "test_by_origin": dict(Counter(it.origin for it in test)),
        "contested_in_test": sum(it.contested for it in test),
        "dev_public_n": dev_public_n,
        "seed": seed,
    }
    inputs = [public_yaml, author_yaml]
    write_manifest(test_path.parent, "testset-build", inputs, [test_path, cells_path], report)
    write_manifest(dev_path.parent, "testset-build", inputs, [dev_path], report)
    return report
