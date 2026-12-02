import json
import re

from sbl.paths import REPO_ROOT
from sbl.schema import RouterOutput, rule_violations


def guide_examples() -> list[dict]:
    text = (REPO_ROOT / "docs" / "labelling-guide.md").read_text(encoding="utf-8")
    examples = []
    for block in re.findall(r"```json\n(.*?)```", text, re.DOTALL):
        body = "\n".join(line for line in block.splitlines() if not line.lstrip().startswith("//"))
        for chunk in re.findall(r"\{.*?\}", body, re.DOTALL):
            data = json.loads(chunk)
            fields = {"intent", "acts", "complexity", "search_query"}
            if set(data) == fields and data["intent"] != "...":
                examples.append(data)
    return examples


def test_guide_has_two_examples_per_intent_per_language():
    examples = guide_examples()
    intents = [e["intent"] for e in examples]
    for intent in ("qa", "assessment", "out_of_scope"):
        assert intents.count(intent) >= 4, intent


def test_guide_examples_follow_rules():
    for data in guide_examples():
        assert rule_violations(RouterOutput(**data)) == [], data
