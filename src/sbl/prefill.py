"""Pre-fill gold labels for public Q&A candidates, for the author to review (design, 5.1).

The pre-fill model is a local model that is not among the compared configurations. Its output
is only a starting point: every row is reviewed and corrected by the author (`reviewed: true`)
before it can enter the test or dev set.
"""

import random
from collections import defaultdict
from pathlib import Path

from sbl.data import write_yaml_list
from sbl.llm import Endpoint, call
from sbl.schema import parse_router_output, router_json_schema
from sbl.sources.faq import FaqCandidate

REVIEW_KEYS = [
    "id",
    "text",
    "original_question",
    "lang",
    "source",
    "source_url",
    "pair_key",
    "reworded",
    "intent",
    "acts",
    "complexity",
    "search_query",
    "contested",
    "relevant_provisions",
    "notes",
    "reviewed",
]

INSTRUCTIONS = (
    "You label user messages for a router, following the labelling guide below exactly. "
    "Reply with the JSON object only.\n\n"
)


def sample_candidates(
    cands: list[FaqCandidate], n: int, seed: int = 13, out_share: float = 0.15
) -> list[FaqCandidate]:
    """Pick n questions, at most one language version per translation pair.

    A share `out_share` comes from out-of-scope sources; languages alternate so Italian and
    English stay balanced across the picked pairs.
    """
    groups: dict[str, list[FaqCandidate]] = defaultdict(list)
    for c in cands:
        groups[c.pair_key or c.id].append(c)
    by_scope: dict[str, list[list[FaqCandidate]]] = {"in": [], "out": []}
    for key in sorted(groups):
        by_scope[groups[key][0].scope].append(groups[key])
    rng = random.Random(seed)
    for g in by_scope.values():
        rng.shuffle(g)
    n_out = min(round(n * out_share), len(by_scope["out"]))
    chosen = by_scope["out"][:n_out] + by_scope["in"][: n - n_out]
    picked = []
    for i, group in enumerate(chosen):
        want = "it" if i % 2 == 0 else "en"
        match = [c for c in group if c.lang == want]
        picked.append(match[0] if match else group[0])
    return picked


def _row(c: FaqCandidate, parsed) -> dict:
    return {
        "id": c.id,
        "text": c.question,
        "original_question": c.question,
        "lang": c.lang,
        "source": c.source,
        "source_url": c.source_url,
        "pair_key": c.pair_key,
        "reworded": False,
        "intent": parsed.intent if parsed else None,
        "acts": list(parsed.acts) if parsed else [],
        "complexity": parsed.complexity if parsed else None,
        "search_query": parsed.search_query if parsed else "",
        "contested": False,
        "relevant_provisions": [],
        "notes": "" if parsed else "prefill failed",
        "reviewed": False,
    }


def write_review_file(path: Path, rows: list[dict]) -> None:
    """Write the review file once; never overwrite it (it holds the author's labelling)."""
    if path.exists():
        raise FileExistsError(f"{path} exists and may hold reviewed labels; move it away first")
    write_yaml_list(path, rows)


def prefill(cands: list[FaqCandidate], ep: Endpoint, guide: str) -> list[dict]:
    rows = []
    system = INSTRUCTIONS + guide
    for c in cands:
        result = call(
            ep,
            [{"role": "system", "content": system}, {"role": "user", "content": c.question}],
            json_schema=router_json_schema(),
            max_tokens=300,
        )
        rows.append(_row(c, parse_router_output(result.text)))
    return rows
