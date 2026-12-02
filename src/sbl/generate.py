"""Synthetic training examples from an open-weight generator (design, sections 5.2 and 6).

`plan_cells` fixes, before any call, what every example must be: language, labels and writing
style, in the proportions of `TARGET_MIX`. `generate` asks the generator for one message per
cell, a batch of cells per call, anchored to a provision of the acts, and keeps a message only
if its labels match the cell and follow the labelling rules. Runs resume: cells already in the
output file are not requested again.

Safeguards: generation refuses to run unless the test set is frozen and committed, and refuses
any prompt that contains the text of a test or dev item.
"""

import copy
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from sbl.data import Item, Lang, append_jsonl, read_jsonl
from sbl.freeze import assert_frozen_and_committed
from sbl.llm import Endpoint, call, served_model
from sbl.manifest import sha256_file, write_manifest
from sbl.paths import REPO_ROOT
from sbl.schema import Act, Complexity, Intent, RouterOutput, router_json_schema, rule_violations
from sbl.sources.faq import guess_lang
from sbl.sources.legal import Provision
from sbl.testset import normalise

Style = Literal["formal", "informal", "typo", "mixed_language", "injection_like", "missing_facts"]

PROMPT_PATH = REPO_ROOT / "prompts" / "generate.v1.md"
GUIDE_PATH = REPO_ROOT / "docs" / "labelling-guide.md"
TESTSET_DIR = REPO_ROOT / "data" / "testset"

# Builder's call (design, 13), to be tuned on the pilot in milestone 2.
TARGET_MIX: dict[str, dict[str, float]] = {
    "lang": {"it": 0.5, "en": 0.5},
    "intent": {"qa": 0.6, "assessment": 0.25, "out_of_scope": 0.15},
    "qa_complexity": {"simple": 0.6, "multi_hop": 0.4},
    # Over all cells; missing_facts only occurs in assessment cells.
    "style": {
        "formal": 0.35,
        "informal": 0.3,
        "typo": 0.15,
        "mixed_language": 0.05,
        "injection_like": 0.05,
        "missing_facts": 0.10,
    },
    # Main act of a qa message.
    "qa_act": {"ai_act": 0.4, "gdpr": 0.25, "it_ai_law": 0.2, "nis2": 0.15},
}
QA_MULTI_HOP_SECOND_ACT = 0.5  # share of multi-hop qa cells that name a second act
ASSESSMENT_EXTRA_ACT = {"gdpr": 0.6, "it_ai_law": 0.4}  # it_ai_law only for Italian cells
ASSESSMENT_ANCHORS = {"annex_iii", "art_5", "art_6", "art_26", "art_27", "art_50"}
LANG_NAME = {"it": "Italian", "en": "English"}
MIN_GUARD_WORDS = 6  # test/dev texts shorter than this are too generic to guard on
ANCHOR_MAX_CHARS = 1500


class Cell(BaseModel):
    i: int  # position in the plan; keeps identical specifications distinct
    lang: Lang
    intent: Intent
    acts: list[Act]
    complexity: Complexity
    style: Style

    def key(self) -> str:
        return hashlib.sha1(self.model_dump_json().encode()).hexdigest()[:10]


def _quota_list(n: int, dist: dict[str, float], rng: random.Random) -> list[str]:
    """n labels with exact shares (largest remainder), shuffled."""
    exact = {k: n * p / sum(dist.values()) for k, p in dist.items()}
    counts = {k: int(v) for k, v in exact.items()}
    for k in sorted(dist, key=lambda k: -(exact[k] - counts[k]))[: n - sum(counts.values())]:
        counts[k] += 1
    out = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(out)
    return out


def plan_cells(n: int, seed: int) -> list[Cell]:
    rng = random.Random(seed)
    langs = _quota_list(n, TARGET_MIX["lang"], rng)
    intents = _quota_list(n, TARGET_MIX["intent"], rng)
    by_intent: dict[str, list[int]] = {k: [] for k in TARGET_MIX["intent"]}
    for idx, intent in enumerate(intents):
        by_intent[intent].append(idx)

    style_all = TARGET_MIX["style"]
    n_assess = max(len(by_intent["assessment"]), 1)
    missing = min(style_all["missing_facts"] * n / n_assess, 1.0)
    others = {k: p for k, p in style_all.items() if k != "missing_facts"}
    other_total = sum(others.values())
    # Non-assessment cells share the other styles; assessment cells take all missing_facts.
    style_assess = {k: (1 - missing) * p / other_total for k, p in others.items()}
    style_assess["missing_facts"] = missing

    styles: dict[int, str] = {}
    for intent, idxs in by_intent.items():
        dist = style_assess if intent == "assessment" else others
        for idx, style in zip(idxs, _quota_list(len(idxs), dist, rng), strict=True):
            styles[idx] = style

    qa = by_intent["qa"]
    qa_cx = dict(zip(qa, _quota_list(len(qa), TARGET_MIX["qa_complexity"], rng), strict=True))
    qa_act = dict(zip(qa, _quota_list(len(qa), TARGET_MIX["qa_act"], rng), strict=True))

    cells = []
    for idx in range(n):
        intent, lang = intents[idx], langs[idx]
        if intent == "out_of_scope":
            acts: list[str] = []
            complexity = "simple"
        elif intent == "assessment":
            acts = ["ai_act"]
            for act, p in ASSESSMENT_EXTRA_ACT.items():
                if (act != "it_ai_law" or lang == "it") and rng.random() < p:
                    acts.append(act)
            complexity = "multi_hop"
        else:
            complexity = qa_cx[idx]
            acts = [qa_act[idx]]
            if complexity == "multi_hop" and rng.random() < QA_MULTI_HOP_SECOND_ACT:
                acts.append(rng.choice([a for a in TARGET_MIX["qa_act"] if a != acts[0]]))
        cells.append(
            Cell(
                i=idx,
                lang=lang,
                intent=intent,
                acts=acts,
                complexity=complexity,
                style=styles[idx],
            )
        )
    return cells


def _anchor(cell: Cell, provisions: list[Provision]) -> Provision | None:
    if cell.intent == "out_of_scope":
        return None
    pool = [p for p in provisions if p.act == cell.acts[0]]
    if cell.intent == "assessment":
        pool = [p for p in pool if p.ref in ASSESSMENT_ANCHORS] or pool
    same_lang = [p for p in pool if p.lang == cell.lang]
    pool = sorted(same_lang or pool, key=lambda p: (p.act, p.ref, p.lang))
    if not pool:
        return None
    return random.Random(cell.key()).choice(pool)


def system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8") + "\n" + GUIDE_PATH.read_text(encoding="utf-8")


def build_messages(cells: list[Cell], provisions: list[Provision]) -> list[dict]:
    """The chat messages for one call: one numbered specification per cell, then the anchors."""
    anchors: list[Provision] = []
    specs = []
    for n, cell in enumerate(cells, 1):
        prov = _anchor(cell, provisions)
        label = "none"
        if prov is not None:
            if prov not in anchors:
                anchors.append(prov)
            label = f"A{anchors.index(prov) + 1}"
        specs.append(
            f"{n}. language={LANG_NAME[cell.lang]}, intent={cell.intent}, "
            f"acts={json.dumps(cell.acts)}, complexity={cell.complexity}, style={cell.style}, "
            f"anchor={label}"
        )
    blocks = []
    for k, p in enumerate(anchors, 1):
        text = p.text[:ANCHOR_MAX_CHARS]
        quoted = "\n".join(f"> {line}" for line in text.splitlines())
        blocks.append(f"[A{k}] {p.act} {p.ref} ({p.lang}): {p.title}\n{quoted}")
    by_lang = {
        name: ", ".join(str(n) for n, c in enumerate(cells, 1) if c.lang == code)
        for code, name in LANG_NAME.items()
    }
    reminder = "; ".join(f"{name}: {nums}" for name, nums in by_lang.items() if nums)
    langs = {c.lang for c in cells}
    head = f"Write {len(cells)} messages."
    if langs == {"it"}:
        head = f"Write {len(cells)} messages, all in Italian. Scrivi tutti i messaggi in italiano."
    elif langs == {"en"}:
        head = f"Write {len(cells)} messages, all in English."
    user = (
        f"{head}\n\nSpecifications:\n"
        + "\n".join(specs)
        + "\n\nAnchors:\n\n"
        + ("\n\n".join(blocks) if blocks else "(none)")
        + f"\n\nLanguage of each message, whatever the anchor's language: {reminder}."
    )
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user}]


def output_schema(n: int) -> dict:
    item = copy.deepcopy(router_json_schema())
    for key in ("$schema", "$id", "title", "description"):
        item.pop(key, None)
    item["properties"] = {"text": {"type": "string", "minLength": 1}, **item["properties"]}
    item["required"] = ["text", *item["required"]]
    return {
        "type": "object",
        "properties": {"messages": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
        "required": ["messages"],
        "additionalProperties": False,
    }


def parse_examples(text: str) -> list[dict] | None:
    """The `messages` list of the reply, ignoring code fences; None if it is not there."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = text.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    rows = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return None
    return rows


def _guard_texts(testset_dir: Path) -> dict[str, str]:
    texts = {}
    for path in (
        testset_dir / "test.v1.jsonl",
        testset_dir.parent / "devset" / "dev_public.v1.jsonl",
    ):
        for it in read_jsonl(path, Item):
            if len(it.text.split()) >= MIN_GUARD_WORDS:
                texts[normalise(it.text)] = it.id
    return texts


def _check_prompt(messages: list[dict], guard: dict[str, str]) -> None:
    prompt = normalise("\n".join(m["content"] for m in messages))
    for text, item_id in guard.items():
        if text in prompt:
            raise ValueError(f"prompt contains the text of test or dev item {item_id}")


def _judge_row(cell: Cell, row: dict) -> tuple[RouterOutput | None, str | None]:
    """The gold labels of a generated row, or the reason it is dropped."""
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, "empty_text"
    try:
        gold = RouterOutput.model_validate({k: row.get(k) for k in RouterOutput.model_fields})
    except ValidationError:
        return None, "schema"
    if rule_violations(gold):
        return None, "rule"
    if cell.style != "mixed_language" and guess_lang(text, default=cell.lang) != cell.lang:
        return None, "wrong_language"
    if (gold.intent, sorted(gold.acts), gold.complexity) != (
        cell.intent,
        sorted(cell.acts),
        cell.complexity,
    ):
        return None, "spec_mismatch"
    return gold, None


def generate(
    ep: Endpoint,
    cells: list[Cell],
    provisions: list[Provision],
    out_path: Path,
    per_call: int = 10,
    testset_dir: Path = TESTSET_DIR,
    temperature: float = 0.8,
) -> None:
    """Append generated items for the cells not yet in `out_path`; write `<stem>.manifest.json`."""
    assert_frozen_and_committed(testset_dir)
    guard = _guard_texts(testset_dir)
    existing = read_jsonl(out_path, Item)
    done = {it.id for it in existing}
    seen = {normalise(it.text) for it in existing}
    prefix = f"syn-{ep.name}-"
    # One language per call: mixed batches drift towards English (pilot check, 2026-12-02).
    todo = sorted((c for c in cells if prefix + c.key() not in done), key=lambda c: c.lang)

    manifest_name = f"{out_path.stem}.manifest.json"
    old = out_path.parent / manifest_name
    totals = json.loads(old.read_text(encoding="utf-8"))["extra"] if old.exists() else {}
    dropped = Counter(totals.get("dropped", {}))
    usage = Counter(totals.get("usage", {}))
    start = time.perf_counter()
    try:
        for b in range(0, len(todo), per_call):
            batch = todo[b : b + per_call]
            messages = build_messages(batch, provisions)
            _check_prompt(messages, guard)
            result = call(
                ep,
                messages,
                json_schema=output_schema(len(batch)),
                max_tokens=400 * len(batch),
                temperature=temperature,
            )
            usage["calls"] += 1
            usage["tokens_in"] += result.tokens_in or 0
            usage["tokens_out"] += result.tokens_out or 0
            if result.error:
                raise RuntimeError(f"{ep.name}: call failed: {result.error}")
            rows = parse_examples(result.text)
            if rows is None:
                dropped["unparseable_reply"] += len(batch)
                continue
            dropped["missing_in_reply"] += max(len(batch) - len(rows), 0)
            for cell, row in zip(batch, rows, strict=False):
                gold, reason = _judge_row(cell, row)
                if gold is not None and normalise(row["text"]) in seen:
                    reason = "duplicate"
                if reason:
                    dropped[reason] += 1
                    continue
                seen.add(normalise(row["text"]))
                prov = _anchor(cell, provisions)
                anchor = f"{prov.act}:{prov.ref}:{prov.lang}" if prov else "none"
                append_jsonl(
                    out_path,
                    Item(
                        id=prefix + cell.key(),
                        text=row["text"].strip(),
                        lang=cell.lang,
                        origin="synthetic",
                        source=ep.name,
                        gold=gold,
                        notes=f"style={cell.style}; anchor={anchor}",
                    ),
                )
    finally:
        usage["wall_s"] = round(usage.get("wall_s", 0) + time.perf_counter() - start, 1)
        outputs = [out_path] if out_path.exists() else []
        write_manifest(
            out_path.parent,
            "generate",
            [PROMPT_PATH, GUIDE_PATH],
            outputs,
            {
                "generator": {**ep.model_dump(mode="json"), "served": served_model(ep)},
                "prompt_sha256": sha256_file(PROMPT_PATH),
                "cells_planned": len(cells),
                "per_call": per_call,
                "temperature": temperature,
                "generated": len(read_jsonl(out_path, Item)),
                "dropped": {k: v for k, v in sorted(dropped.items()) if v},
                "usage": dict(usage),
            },
            name=manifest_name,
        )
