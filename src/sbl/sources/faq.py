"""Questions from official public Q&A pages (design, section 5.1).

Only questions are kept; answers are not needed. Every candidate carries its source URL,
licence and attribution, and is reviewed and labelled by the author before it enters a set.
"""

import hashlib
import re
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup
from pydantic import BaseModel

from sbl.data import Lang
from sbl.sources import fetch

COMMISSION_LICENCE = "CC BY 4.0, © European Union"
EDPB_LICENCE = "EDPB reuse notice: reuse authorised, source acknowledged, meaning not distorted"
DS = "https://digital-strategy.ec.europa.eu"
EDPB_FAQ = "https://www.edpb.europa.eu/sme/find-practical-info/faq"
SERVICE_DESK = "https://ai-act-service-desk.ec.europa.eu"


class FaqSource(BaseModel):
    key: str
    parser: Literal["commission_accordion", "edpb_teaser"]
    urls: dict[Lang, str]
    pages: int = 1
    scope: Literal["in", "out"]
    licence: str
    attribution: str


def _ds(key: str, slug: str, scope: Literal["in", "out"]) -> FaqSource:
    return FaqSource(
        key=key,
        parser="commission_accordion",
        urls={"en": f"{DS}/en/faqs/{slug}", "it": f"{DS}/it/faqs/{slug}"},
        scope=scope,
        licence=COMMISSION_LICENCE,
        attribution=f"© European Union, 2026, {DS}/en/faqs/{slug}",
    )


FAQ_SOURCES: list[FaqSource] = [
    FaqSource(
        key="ai_act_service_desk",
        parser="commission_accordion",
        urls={"en": f"{SERVICE_DESK}/en/faq", "it": f"{SERVICE_DESK}/it/faq"},
        pages=7,
        scope="in",
        licence=COMMISSION_LICENCE,
        attribution=f"© European Union, 2026, {SERVICE_DESK}/en/faq",
    ),
    _ds("navigating_ai_act", "navigating-ai-act", "in"),
    _ds("ai_literacy_qa", "ai-literacy-questions-answers", "in"),
    _ds("ai_act_art50_transparency", "transparency-obligations-under-article-50-ai-act", "in"),
    _ds("gpai_qa", "general-purpose-ai-models-ai-act-questions-answers", "in"),
    _ds("gpai_code_of_practice_qa", "questions-and-answers-code-practice-general-purpose-ai", "in"),
    _ds(
        "nis2_faq",
        "directive-measures-high-common-level-cybersecurity-across-union-nis2-directive-faqs",
        "in",
    ),
    FaqSource(
        key="edpb_sme_faq",
        parser="edpb_teaser",
        urls={"en": f"{EDPB_FAQ}_en", "it": f"{EDPB_FAQ}_it"},
        pages=3,
        scope="in",
        licence=EDPB_LICENCE,
        attribution=f"European Data Protection Board, {EDPB_FAQ}_en",
    ),
    _ds("dsa_qa", "digital-services-act-questions-and-answers", "out"),
    _ds("dsa_trusted_flaggers", "trusted-flaggers-under-dsa-questions-and-answers", "out"),
    _ds("kids_act", "kids-act-explained", "out"),
    _ds("roaming_qa", "roaming-questions-answers", "out"),
]

_BY_KEY = {s.key: s for s in FAQ_SOURCES}


class FaqCandidate(BaseModel):
    id: str
    question: str
    lang: Lang
    source: str
    source_url: str
    licence: str
    attribution: str
    scope: Literal["in", "out"]
    category: str | None = None
    notes: str = ""
    pair_key: str | None = None  # same value for translations of one question (source:page:index)


_IT = set(
    "il lo la i gli le di da del della dei delle degli che è e per un una uno non sono chi come "
    "quando cosa quali quale nel nella nei si con al alla ai dove perché può devo posso "
    "deve".split()
)
_EN = set(
    "the of and to is are a an who what when how does do in for on with under which can i my "
    "be by this that it".split()
)


def guess_lang(text: str, default: Lang = "en") -> Lang:
    """Crude stopword vote between Italian and English; ties return `default`."""
    words = re.findall(r"[a-zàèéìòù]+", text.casefold())
    it = sum(w in _IT for w in words)
    en = sum(w in _EN for w in words)
    if it == en:
        return default
    return "it" if it > en else "en"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(" ", " ").replace("\xa0", " ")).strip()


def _make(
    src: FaqSource, question: str, page_lang: Lang, url: str, category: str | None
) -> FaqCandidate:
    lang = guess_lang(question, default=page_lang)
    notes = "" if lang == page_lang else f"page language {page_lang}, question looks {lang}"
    digest = hashlib.sha1(question.casefold().encode()).hexdigest()[:8]
    return FaqCandidate(
        id=f"{src.key}-{lang}-{digest}",
        question=question,
        lang=lang,
        source=src.key,
        source_url=url,
        licence=src.licence,
        attribution=src.attribution,
        scope=src.scope,
        category=category,
        notes=notes,
    )


def parse(source_key: str, html: str, url: str, lang: Lang) -> list[FaqCandidate]:
    src = _BY_KEY[source_key]
    soup = BeautifulSoup(html, "lxml")
    out: list[FaqCandidate] = []
    if src.parser == "commission_accordion":
        for summary in soup.select("summary.ecl-accordion__toggle"):
            strong = summary.select_one("strong")
            meta = summary.select_one(".ecl-content-block__primary-meta-item")
            question = _clean((strong or summary).get_text(" "))
            category = _clean(meta.get_text(" ")) if meta else None
            if question:
                out.append(_make(src, question, lang, url, category))
    else:
        for title in soup.select("summary.node-faq-teaser__summary h3"):
            question = _clean(title.get_text(" "))
            if question:
                out.append(_make(src, question, lang, url, None))
    return out


def dedupe(cands: list[FaqCandidate]) -> list[FaqCandidate]:
    """Drop repeated questions (same text, case-insensitive), keeping the first."""
    seen: set[str] = set()
    kept = []
    for c in cands:
        key = c.question.casefold()
        if key not in seen:
            seen.add(key)
            kept.append(c)
    return kept


def collect(cache_dir: Path, min_interval_s: float = 5.0) -> list[FaqCandidate]:
    cands: list[FaqCandidate] = []
    for src in FAQ_SOURCES:
        for lang, base in src.urls.items():
            for page in range(src.pages):
                url = base if page == 0 else f"{base}?page={page}"
                html = fetch.get(url, cache_dir, min_interval_s)
                for i, c in enumerate(parse(src.key, html, url, lang)):
                    c.pair_key = f"{src.key}:{page}:{i}"
                    cands.append(c)
    return dedupe(cands)
