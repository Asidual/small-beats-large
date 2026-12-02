"""Synthetic part of the dev set and the few-shot examples (design, 5.1 and 7).

Both come from the deduplicated pilot generation, never from the test set. The few-shot
examples go into the shared prompt of configurations 1–3; they must show every intent, both
languages, every act and a multi-hop question. The dev items are a stratified sample of the
rest. Neither set may be used for training: the training stage excludes their ids.
"""

import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from sbl.data import Item, read_jsonl, write_jsonl
from sbl.manifest import write_manifest
from sbl.testset import stratified_sample

FEWSHOT_MAX_CHARS = 500  # keep the shared prompt short


class FewShotError(ValueError):
    pass


def _requirements() -> list[tuple[str, Callable[[Item], bool]]]:
    reqs: list[tuple[str, Callable[[Item], bool]]] = []
    for intent in ("qa", "assessment", "out_of_scope"):
        for lang in ("it", "en"):
            reqs.append(
                (
                    f"{intent} {lang}",
                    lambda it, i=intent, la=lang: (it.gold.intent, it.lang) == (i, la),
                )
            )
    reqs.append(
        ("multi_hop qa", lambda it: it.gold.intent == "qa" and it.gold.complexity == "multi_hop")
    )
    for act in ("ai_act", "gdpr", "nis2", "it_ai_law"):
        reqs.append((f"act {act}", lambda it, a=act: a in it.gold.acts))
    return reqs


def _style(it: Item) -> str:
    for part in it.notes.split(";"):
        key, _, value = part.strip().partition("=")
        if key == "style":
            return value
    return ""


def _pick_fewshot(pool: list[Item], n: int, rng: random.Random) -> list[Item]:
    short = [it for it in pool if len(it.text) <= FEWSHOT_MAX_CHARS] or pool
    cands = sorted(short, key=lambda it: it.id)
    unmet = _requirements()
    missing = [name for name, ok in unmet if not any(ok(it) for it in cands)]
    if missing:
        raise FewShotError("no candidate for: " + ", ".join(missing))
    picked: list[Item] = []
    while unmet:
        gain = {it.id: sum(ok(it) for _, ok in unmet) for it in cands if it not in picked}
        best = max(gain.values())
        choice = rng.choice([it for it in cands if gain.get(it.id) == best])
        picked.append(choice)
        unmet = [(name, ok) for name, ok in unmet if not ok(choice)]
    if len(picked) > n:
        raise FewShotError(f"coverage needs {len(picked)} examples; n_fewshot is {n}")
    while len(picked) < n:
        rest = [it for it in cands if it not in picked]
        if not rest:
            break
        styles = {_style(it) for it in picked}
        fresh = [it for it in rest if _style(it) not in styles] or rest
        picked.append(rng.choice(fresh))
    return picked


def select(
    pool: list[Item], n_dev: int = 60, n_fewshot: int = 10, seed: int = 13
) -> tuple[list[Item], list[Item]]:
    """(dev items, few-shot examples), disjoint, both sorted by id."""
    rng = random.Random(seed)
    shots = _pick_fewshot(pool, n_fewshot, rng)
    shot_ids = {it.id for it in shots}
    rest = [it for it in pool if it.id not in shot_ids]
    if len(rest) < n_dev:
        raise ValueError(f"only {len(rest)} items left for a dev set of {n_dev}")
    dev = stratified_sample(rest, n_dev, seed)
    return sorted(dev, key=lambda it: it.id), sorted(shots, key=lambda it: it.id)


def build(
    pool_paths: list[Path],
    dev_path: Path,
    shots_path: Path,
    n_dev: int = 60,
    n_fewshot: int = 10,
    seed: int = 13,
) -> dict:
    """Write both files once; a new selection needs new file names (v2)."""
    for p in (dev_path, shots_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; a new selection needs a new version")
    pool: dict[str, Item] = {}
    for path in pool_paths:
        for it in read_jsonl(path, Item):
            pool.setdefault(it.id, it)
    dev, shots = select(list(pool.values()), n_dev, n_fewshot, seed)
    write_jsonl(dev_path, dev)
    write_jsonl(shots_path, shots)
    report = {
        "pool": len(pool),
        "dev": len(dev),
        "fewshot": len(shots),
        "seed": seed,
        "dev_cells": {
            f"{lang}/{intent}": n
            for (lang, intent), n in sorted(
                Counter((it.lang, it.gold.intent) for it in dev).items()
            )
        },
        "fewshot_ids": [it.id for it in shots],
    }
    write_manifest(
        dev_path.parent,
        "devset-build",
        pool_paths,
        [dev_path, shots_path],
        report,
        name=f"{dev_path.stem}.manifest.json",
    )
    return report
