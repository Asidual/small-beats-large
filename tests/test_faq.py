from pathlib import Path

import pytest
from fake_api import Reply

from sbl.sources import fetch
from sbl.sources.faq import FAQ_SOURCES, dedupe, guess_lang, parse

FIX = Path(__file__).parent / "fixtures" / "faq"
SD = "https://ai-act-service-desk.ec.europa.eu/en/faq"


def load(name: str) -> str:
    return (FIX / f"{name}.html").read_text(encoding="utf-8")


def test_parse_service_desk_en():
    cands = parse("ai_act_service_desk", load("sd_en"), SD, "en")
    assert len(cands) == 3
    first = cands[0]
    assert first.question == (
        "Who is a provider of an AI system and what transparency obligations apply "
        "to them under Article 50 AI Act?"
    )
    assert first.category == "Transparency rules"
    assert first.lang == "en"
    assert first.source == "ai_act_service_desk"
    assert first.source_url == SD
    assert first.licence.startswith("CC BY 4.0")


def test_parse_service_desk_it_detects_untranslated_question():
    cands = parse("ai_act_service_desk", load("sd_it"), SD.replace("/en/", "/it/"), "it")
    assert cands[1].question == "Chi è responsabile e a chi è rivolto?"
    assert cands[1].lang == "it"
    assert cands[0].lang == "en"
    assert "page language it" in cands[0].notes


def test_parse_navigating_ai_act():
    url = "https://digital-strategy.ec.europa.eu/en/faqs/navigating-ai-act"
    cands = parse("navigating_ai_act", load("nav_en"), url, "en")
    assert [c.question for c in cands][:2] == [
        "Why do we need to regulate the use of Artificial Intelligence?",
        "To whom does the AI Act apply?",
    ]


def test_parse_edpb():
    url = "https://www.edpb.europa.eu/sme/find-practical-info/faq_en"
    cands = parse("edpb_sme_faq", load("edpb_en"), url, "en")
    assert len(cands) == 3
    assert cands[0].question == "How do I respond to a request for erasure?"
    assert "EDPB" in cands[0].licence


def test_ids_stable():
    a = parse("ai_act_service_desk", load("sd_en"), SD, "en")
    b = parse("ai_act_service_desk", load("sd_en"), SD, "en")
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].id.startswith("ai_act_service_desk-en-")


def test_dedupe_same_question_across_pages():
    en = parse("ai_act_service_desk", load("sd_en"), SD, "en")
    it = parse("ai_act_service_desk", load("sd_it"), SD, "it")
    merged = dedupe(en + it)
    questions = [c.question for c in merged]
    assert len(questions) == len(set(questions)) == 5


def test_guess_lang():
    assert guess_lang("Chi deve fare la valutazione d'impatto sui diritti fondamentali?") == "it"
    assert guess_lang("Who must carry out a fundamental rights impact assessment?") == "en"


def test_sources_have_licence_and_both_languages():
    for src in FAQ_SOURCES:
        assert src.licence and src.attribution
        assert set(src.urls) <= {"en", "it"} and src.urls


def test_fetch_uses_cache(fake_api, tmp_path):
    fake_api.get_routes = {
        "/robots.txt": Reply(
            body=b"User-agent: *\nDisallow: /private/\n", content_type="text/plain"
        ),
        "/faq": Reply(body="<p>è</p>".encode(), content_type="text/html; charset=utf-8"),
    }
    url = f"{fake_api.root}/faq"
    assert fetch.get(url, tmp_path, min_interval_s=0) == "<p>è</p>"
    n = len(fake_api.requests)
    assert fetch.get(url, tmp_path, min_interval_s=0) == "<p>è</p>"
    assert len(fake_api.requests) == n


def test_fetch_respects_robots(fake_api, tmp_path):
    fake_api.get_routes = {
        "/robots.txt": Reply(
            body=b"User-agent: *\nDisallow: /private/\n", content_type="text/plain"
        ),
    }
    with pytest.raises(PermissionError):
        fetch.get(f"{fake_api.root}/private/x", tmp_path, min_interval_s=0)


def test_fetch_retries_on_429(fake_api, tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(fetch, "_sleep", slept.append)
    fake_api.get_routes = {"/robots.txt": Reply(body=b"", content_type="text/plain")}
    calls = {"n": 0}
    ok = Reply(body=b"<p>ok</p>", content_type="text/html")
    busy = Reply(status=429, body=b"slow down", headers={"retry-after": "7"})

    class Routes(dict):
        def get(self, path, default=None):
            if path == "/page":
                calls["n"] += 1
                return busy if calls["n"] < 3 else ok
            return super().get(path, default)

    fake_api.get_routes = Routes(fake_api.get_routes)
    assert fetch.get(f"{fake_api.root}/page", tmp_path, min_interval_s=0) == "<p>ok</p>"
    assert calls["n"] == 3
    assert slept.count(7.0) == 2


def test_collect_pairs_translations(monkeypatch, tmp_path):
    from sbl.sources import faq

    pages = {"en": load("sd_en"), "it": load("sd_it")}
    monkeypatch.setattr(faq, "FAQ_SOURCES", [faq._BY_KEY["ai_act_service_desk"]])
    monkeypatch.setattr(
        faq.fetch, "get", lambda url, cache, interval: pages["it" if "/it/" in url else "en"]
    )
    monkeypatch.setattr(faq._BY_KEY["ai_act_service_desk"], "pages", 1)
    cands = faq.collect(tmp_path)
    by_q = {c.question: c for c in cands}
    en = by_q["Who is responsible, and who is this aimed at?"]
    it = by_q["Chi è responsabile e a chi è rivolto?"]
    assert en.pair_key == it.pair_key == "ai_act_service_desk:0:1"


def test_fetch_refuses_bot_challenge(fake_api, tmp_path):
    fake_api.get_routes = {
        "/robots.txt": Reply(body=b"", content_type="text/plain"),
        "/act": Reply(status=202, body=b"", headers={"x-amzn-waf-action": "challenge"}),
        "/empty": Reply(status=200, body=b"", content_type="text/html"),
    }
    for path in ("/act", "/empty"):
        with pytest.raises(fetch.NotAPage):
            fetch.get(f"{fake_api.root}{path}", tmp_path, min_interval_s=0)
    assert not list(tmp_path.iterdir())


def test_fetch_sends_headers_and_caches_per_header(fake_api, tmp_path):
    fake_api.get_routes = {
        "/robots.txt": Reply(body=b"", content_type="text/plain"),
        "/doc": Reply(body=b"<p>x</p>", content_type="text/html"),
    }
    url = f"{fake_api.root}/doc"
    fetch.get(url, tmp_path, min_interval_s=0, headers={"Accept-Language": "ita"})
    assert fake_api.requests[-1]["headers"]["Accept-Language"] == "ita"
    fetch.get(url, tmp_path, min_interval_s=0, headers={"Accept-Language": "eng"})
    assert fake_api.requests[-1]["headers"]["Accept-Language"] == "eng"
    assert len(list(tmp_path.iterdir())) == 2
