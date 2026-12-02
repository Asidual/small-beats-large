"""Near-duplicate check between synthetic examples and the test and dev sets (design, 5.3).

Two signals: character 5-gram Jaccard similarity on normalised text catches copies and light
edits; cosine similarity of multilingual embeddings catches paraphrases and translations. A
candidate is dropped if either signal crosses its threshold against any test or dev item.

The thresholds are starting points, to be checked by reading the flagged pairs of the pilot:
too low drops good training data, too high lets test items leak into training.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from sbl.data import Item, read_jsonl, write_jsonl
from sbl.llm import Endpoint, embed
from sbl.testset import normalise

__all__ = ["Pair", "char_ngram_jaccard", "find_near_duplicates", "normalise", "run"]

EMBED_BATCH = 64


class Pair(NamedTuple):
    cand: str
    ref: str
    method: str  # "ngram" or "embedding"
    score: float


def _grams(text: str, n: int) -> set[str]:
    t = normalise(text)
    if len(t) <= n:
        return {t}
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def char_ngram_jaccard(a: str, b: str, n: int = 5) -> float:
    ga, gb = _grams(a, n), _grams(b, n)
    union = ga | gb
    return len(ga & gb) / len(union) if union else 1.0


def _unit_vectors(ep: Endpoint, texts: list[str]) -> np.ndarray:
    rows: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        rows += embed(ep, texts[i : i + EMBED_BATCH])
    m = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


def find_near_duplicates(
    cands: list[Item],
    refs: list[Item],
    embed_ep: Endpoint | None,
    jaccard_thr: float = 0.5,
    cos_thr: float = 0.90,
) -> list[Pair]:
    """At most one Pair per flagged candidate: its closest reference, n-gram match first."""
    if not cands or not refs:
        return []
    ref_grams = [_grams(r.text, 5) for r in refs]
    flagged: dict[str, Pair] = {}
    for c in cands:
        g = _grams(c.text, 5)
        best, best_ref = 0.0, None
        for r, rg in zip(refs, ref_grams, strict=True):
            union = g | rg
            score = len(g & rg) / len(union) if union else 1.0
            if score > best:
                best, best_ref = score, r
        if best_ref is not None and best >= jaccard_thr:
            flagged[c.id] = Pair(c.id, best_ref.id, "ngram", round(best, 4))

    if embed_ep is not None:
        rest = [c for c in cands if c.id not in flagged]
        if rest:
            cv = _unit_vectors(embed_ep, [c.text for c in rest])
            rv = _unit_vectors(embed_ep, [r.text for r in refs])
            sims = cv @ rv.T
            for i, c in enumerate(rest):
                j = int(np.argmax(sims[i]))
                if sims[i, j] >= cos_thr:
                    flagged[c.id] = Pair(c.id, refs[j].id, "embedding", round(float(sims[i, j]), 4))
    return [flagged[c.id] for c in cands if c.id in flagged]


def run(
    cands_path: Path,
    refs_paths: list[Path],
    out_path: Path,
    embed_ep: Endpoint | None,
    jaccard_thr: float = 0.5,
    cos_thr: float = 0.90,
) -> dict:
    """Write the kept candidates to `out_path` and `<stem>.dedup_report.json` beside it."""
    for p in refs_paths:
        if not p.exists():
            raise FileNotFoundError(f"reference file missing: {p}")
    cands = read_jsonl(cands_path, Item)
    refs = [it for p in refs_paths for it in read_jsonl(p, Item)]
    pairs = find_near_duplicates(cands, refs, embed_ep, jaccard_thr, cos_thr)
    drop = {p.cand for p in pairs}
    kept = [c for c in cands if c.id not in drop]
    write_jsonl(out_path, kept)
    texts = {it.id: it.text for it in [*cands, *refs]}
    report = {
        "candidates_file": cands_path.name,
        "refs_files": [p.name for p in refs_paths],
        "jaccard_threshold": jaccard_thr,
        "cosine_threshold": cos_thr,
        "embedding_model": embed_ep.model if embed_ep else None,
        "counts": {
            "candidates": len(cands),
            "flagged": len(pairs),
            "kept": len(kept),
            "ngram": sum(p.method == "ngram" for p in pairs),
            "embedding": sum(p.method == "embedding" for p in pairs),
        },
        "pairs": [
            {**p._asdict(), "cand_text": texts[p.cand], "ref_text": texts[p.ref]} for p in pairs
        ],
    }
    path = out_path.with_name(f"{out_path.stem}.dedup_report.json")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return report
