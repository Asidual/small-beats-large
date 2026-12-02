from typing import get_args

from sbl.schema import (
    Act,
    Complexity,
    Intent,
    RouterOutput,
    parse_router_output,
    router_json_schema,
    rule_violations,
)


def out(**kw) -> RouterOutput:
    base = {"intent": "qa", "acts": ["ai_act"], "complexity": "simple", "search_query": "q"}
    base.update(kw)
    return RouterOutput(**base)


def test_out_of_scope_rules():
    o = out(intent="out_of_scope", acts=["gdpr"], search_query="")
    assert "out_of_scope requires empty acts" in rule_violations(o)
    o = out(intent="out_of_scope", acts=[], complexity="multi_hop", search_query="")
    assert "out_of_scope requires complexity simple" in rule_violations(o)
    o = out(intent="out_of_scope", acts=[], search_query="x")
    assert "out_of_scope requires empty search_query" in rule_violations(o)
    assert rule_violations(out(intent="out_of_scope", acts=[], search_query="")) == []


def test_assessment_rules():
    o = out(intent="assessment", acts=["gdpr"], complexity="multi_hop")
    assert "assessment requires ai_act" in rule_violations(o)
    o = out(intent="assessment", acts=["ai_act"], complexity="simple")
    assert "assessment requires multi_hop" in rule_violations(o)


def test_acts_no_duplicates():
    assert "duplicate acts" in rule_violations(out(acts=["gdpr", "gdpr"]))


def test_qa_rules():
    assert "qa requires at least one act" in rule_violations(out(acts=[]))
    assert "qa requires non-empty search_query" in rule_violations(out(search_query="  "))


def test_qa_valid():
    o = out(search_query="fundamental rights impact assessment")
    assert rule_violations(o) == []


def test_parse_tolerant():
    text = (
        'Sure!\n```json\n{"intent":"qa","acts":["gdpr"],'
        '"complexity":"simple","search_query":"q"}\n```'
    )
    parsed = parse_router_output(text)
    assert parsed == out(acts=["gdpr"])
    assert parse_router_output('{"intent":"qa"') is None
    extra = '{"intent":"qa","acts":[],"complexity":"simple","search_query":"q","extra":1}'
    assert parse_router_output(extra) is None
    assert parse_router_output("") is None
    assert (
        parse_router_output('{"intent":"maybe","acts":[],"complexity":"simple","search_query":""}')
        is None
    )


def test_parse_braces_inside_string():
    text = '{"intent":"qa","acts":["gdpr"],"complexity":"simple","search_query":"a {b} c"} tail'
    assert parse_router_output(text).search_query == "a {b} c"


def test_schema_file_matches_model():
    props = router_json_schema()["properties"]
    assert set(props["intent"]["enum"]) == set(get_args(Intent))
    assert set(props["complexity"]["enum"]) == set(get_args(Complexity))
    assert set(props["acts"]["items"]["enum"]) == set(get_args(Act))
    assert router_json_schema()["additionalProperties"] is False
