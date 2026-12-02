from collections import Counter

import pytest
from fake_api import sse_reply

from sbl import llm
from sbl.llm import Endpoint
from sbl.prefill import REVIEW_KEYS, prefill, sample_candidates
from sbl.sources.faq import FaqCandidate


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def cand(i: int, lang: str = "en", scope: str = "in", pair: str | None = None) -> FaqCandidate:
    return FaqCandidate(
        id=f"src-{lang}-{i:04d}",
        question=f"Question {i} {lang}?",
        lang=lang,
        source="src",
        source_url="https://example.org/faq",
        licence="CC BY 4.0",
        attribution="© European Union",
        scope=scope,
        pair_key=pair or f"src:0:{i}",
    )


def ep(url: str) -> Endpoint:
    return Endpoint(
        name="p", base_url=url, model="m", api_key_env=None, supports_json_schema=True, local=True
    )


GOOD = '{"intent":"qa","acts":["gdpr"],"complexity":"simple","search_query":"erasure request"}'


def test_prefill_row_shape(fake_api):
    fake_api.replies = [sse_reply(GOOD)]
    rows = prefill([cand(1)], ep(fake_api.url), guide="GUIDE")
    assert list(rows[0]) == REVIEW_KEYS
    row = rows[0]
    assert row["reviewed"] is False
    assert row["text"] == row["original_question"] == "Question 1 en?"
    assert row["reworded"] is False
    assert (row["intent"], row["acts"], row["search_query"]) == ("qa", ["gdpr"], "erasure request")
    assert "GUIDE" in fake_api.requests[-1]["json"]["messages"][0]["content"]


def test_prefill_invalid_output(fake_api):
    fake_api.replies = [sse_reply("I am not JSON")]
    row = prefill([cand(1)], ep(fake_api.url), guide="G")[0]
    assert row["intent"] is None
    assert row["notes"] == "prefill failed"


def test_sample_one_language_per_pair_and_balanced():
    pool = []
    for i in range(200):
        pool.append(cand(i, "en", pair=f"src:0:{i}"))
        pool.append(cand(i, "it", pair=f"src:0:{i}"))
    picked = sample_candidates(pool, n=100, seed=13)
    assert len(picked) == 100
    assert len({c.pair_key for c in picked}) == 100
    langs = Counter(c.lang for c in picked)
    assert abs(langs["it"] / 100 - 0.5) <= 0.05


def test_sample_out_of_scope_share():
    pool = [cand(i, "en", "in") for i in range(150)] + [
        cand(1000 + i, "en", "out") for i in range(60)
    ]
    picked = sample_candidates(pool, n=100, seed=1, out_share=0.15)
    assert Counter(c.scope for c in picked)["out"] == 15


def test_sample_deterministic():
    pool = [cand(i, "en" if i % 2 else "it") for i in range(80)]
    assert [c.id for c in sample_candidates(pool, 30, seed=5)] == [
        c.id for c in sample_candidates(pool, 30, seed=5)
    ]


def test_review_file_never_overwritten(tmp_path):
    from sbl.prefill import write_review_file

    path = tmp_path / "public_review.yaml"
    write_review_file(path, [{"id": "a", "reviewed": True}])
    with pytest.raises(FileExistsError):
        write_review_file(path, [{"id": "b", "reviewed": False}])
    assert "id: a" in path.read_text(encoding="utf-8")
