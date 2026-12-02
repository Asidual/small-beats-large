"""Router output schema (v1) and the labelling rules from the design, section 2.1."""

import json
import re
from functools import cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from sbl.paths import REPO_ROOT

Intent = Literal["qa", "assessment", "out_of_scope"]
Act = Literal["ai_act", "gdpr", "nis2", "it_ai_law"]
Complexity = Literal["simple", "multi_hop"]

SCHEMA_PATH = REPO_ROOT / "schema" / "router.v1.json"


class RouterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    acts: list[Act]
    complexity: Complexity
    search_query: str


def rule_violations(o: RouterOutput) -> list[str]:
    """Return the labelling rules this output breaks (empty list if none)."""
    problems: list[str] = []
    if len(set(o.acts)) != len(o.acts):
        problems.append("duplicate acts")
    if o.intent == "out_of_scope":
        if o.acts:
            problems.append("out_of_scope requires empty acts")
        if o.complexity != "simple":
            problems.append("out_of_scope requires complexity simple")
        if o.search_query.strip():
            problems.append("out_of_scope requires empty search_query")
    else:
        if not o.acts:
            problems.append(f"{o.intent} requires at least one act")
        if not o.search_query.strip():
            problems.append(f"{o.intent} requires non-empty search_query")
    if o.intent == "assessment":
        if "ai_act" not in o.acts:
            problems.append("assessment requires ai_act")
        if o.complexity != "multi_hop":
            problems.append("assessment requires multi_hop")
    return problems


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _first_json_object(text: str) -> str | None:
    """Return the first balanced {...} span, ignoring braces inside JSON strings."""
    start = text.find("{")
    while start != -1:
        depth, in_str, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def parse_router_output(text: str) -> RouterOutput | None:
    """Parse model output tolerantly (code fences, surrounding prose); None if invalid."""
    if not text:
        return None
    fenced = _FENCE.search(text)
    candidate = _first_json_object(fenced.group(1) if fenced else text)
    if candidate is None:
        return None
    try:
        return RouterOutput.model_validate(json.loads(candidate))
    except (json.JSONDecodeError, ValidationError):
        return None


@cache
def router_json_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
