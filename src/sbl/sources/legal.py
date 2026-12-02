"""Legal texts: the articles of the AI Act, GDPR, NIS2 and Italian Law 132/2025 (design, 5.2).

The articles seed synthetic generation: each generation cell is anchored to one provision, so the
synthetic messages spread over the whole of each act rather than its best-known parts.

Sources:
- EU acts from the Publications Office (Cellar), XHTML by CELEX number, with content negotiation.
  EUR-Lex serves a bot challenge to scripts; it is not worked around (design, 5.2).
- Law 132/2025 from Normattiva, one request per article within a normal browsing session.

Reuse: EU legal acts under Commission Decision 2011/833/EU (attribution); Italian laws are
official acts, excluded from copyright (Law 633/1941, art. 5).
"""

import html
import re
import warnings
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from pydantic import BaseModel

from sbl.data import Lang
from sbl.schema import Act
from sbl.sources import fetch

# Cellar serves XHTML; the HTML parser reads it fine and matches the classes used below.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

CELEX = {"ai_act": "32024R1689", "gdpr": "32016R0679", "nis2": "32022L2555"}
CELLAR_URL = "https://publications.europa.eu/resource/celex/{celex}"
CELLAR_LANG = {"en": "eng", "it": "ita"}
NORMATTIVA_ROOT = "https://www.normattiva.it"
NORMATTIVA_ACT = NORMATTIVA_ROOT + "/uri-res/N2Ls?urn:nir:stato:legge:2025-09-23;132"


class Provision(BaseModel):
    act: Act
    ref: str  # art_26
    lang: Lang
    title: str
    text: str
    source_url: str


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def parse_eurlex(xhtml: str, act: Act, lang: Lang, url: str) -> list[Provision]:
    """One Provision per article (`div#art_N`) and per annex (`div#anx_III` → `annex_iii`).

    Recitals are left out, and so are correlation tables (they map old to new article numbers).
    """
    soup = BeautifulSoup(xhtml, "lxml")
    out = []
    for div in soup.find_all("div", id=re.compile(r"^anx_[IVXLC]+$")):
        heads = div.find_all("p", class_="oj-doc-ti", limit=2)
        title = _clean(heads[1].get_text(" ")) if len(heads) > 1 else ""
        if re.search(r"correlation table|tavola di concordanza", title, re.IGNORECASE):
            continue
        for tag in heads:
            tag.decompose()
        paragraphs = [_clean(p.get_text(" ")) for p in div.find_all("p")]
        out.append(
            Provision(
                act=act,
                ref="annex_" + div["id"].removeprefix("anx_").lower(),
                lang=lang,
                title=title,
                text="\n".join(p for p in paragraphs if p),
                source_url=url,
            )
        )
    annexes, out = out, []
    for div in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        title_div = div.find("div", class_="eli-title")
        title = _clean(title_div.get_text(" ")) if title_div else ""
        for tag in div.find_all(["p"], class_="oj-ti-art", limit=1):
            tag.decompose()
        if title_div:
            title_div.decompose()
        paragraphs = [_clean(p.get_text(" ")) for p in div.find_all("p")]
        text = "\n".join(p for p in paragraphs if p)
        out.append(
            Provision(act=act, ref=div["id"], lang=lang, title=title, text=text, source_url=url)
        )
    return out + annexes


def normattiva_article_links(act_page: str) -> list[str]:
    """Absolute URLs of the articles in force, in page order, without repeats.

    Links marked `imUpdate=true` lead to earlier versions of amended articles; they are skipped.
    The same article can be linked twice (e.g. with `riferimenti=false`); the first link wins.
    """
    links = re.findall(r"""['"]([^'"]*caricaArticolo\?[^'"]+)['"]""", act_page)
    seen, out = set(), []
    for link in links:
        url = urljoin(NORMATTIVA_ROOT, html.unescape(link)).rstrip("&")
        if "imUpdate=true" in url:
            continue
        match = re.search(r"art\.idArticolo=(\d+)", url)
        key = match.group(1) if match else url
        if key not in seen:
            seen.add(key)
            out.append(url)
    return out


def parse_normattiva_article(page: str, url: str) -> Provision | None:
    soup = BeautifulSoup(page, "lxml")
    num = soup.find(class_="article-num-akn")
    if num is None:
        return None
    match = re.search(r"\d+", num.get_text())
    if match is None:
        return None
    heading = soup.find(class_="article-heading-akn") or soup.find(
        class_="article-pre-comma-text-akn"
    )
    commas = soup.find_all(class_="art-comma-div-akn")
    body = commas or soup.find_all(class_="art-just-text-akn")
    text = "\n".join(_clean(c.get_text(" ")) for c in body)
    return Provision(
        act="it_ai_law",
        ref=f"art_{match.group()}",
        lang="it",
        title=_clean(heading.get_text(" ")) if heading else "",
        text=text,
        source_url=url,
    )


def _decode(r: httpx.Response) -> str:
    """Normattiva pages may lack a charset; trust UTF-8 when it decodes, else Windows-1252."""
    try:
        return r.content.decode("utf-8")
    except UnicodeDecodeError:
        return r.content.decode("cp1252")


def _open_session(client: httpx.Client, min_interval_s: float) -> None:
    """Article pages answer only within a session started on the act page (as in a browser)."""
    fetch._wait(urlsplit(NORMATTIVA_ROOT).netloc, min_interval_s)
    client.get(NORMATTIVA_ACT).raise_for_status()


def collect(cache_dir: Path, min_interval_s: float = 5.0) -> list[Provision]:
    provisions: list[Provision] = []
    for act, celex in CELEX.items():
        url = CELLAR_URL.format(celex=celex)
        for lang, code in CELLAR_LANG.items():
            page = fetch.get(
                url,
                cache_dir,
                min_interval_s,
                headers={"Accept": "application/xhtml+xml", "Accept-Language": code},
            )
            provisions += parse_eurlex(page, act, lang, url)  # type: ignore[arg-type]
    agent = {"User-Agent": fetch.USER_AGENT}
    with httpx.Client(follow_redirects=True, timeout=60, headers=agent) as client:
        act_page = fetch.get(
            NORMATTIVA_ACT, cache_dir, min_interval_s, client=client, decode=_decode
        )
        links = normattiva_article_links(act_page)
        if any(not fetch.cache_path(u, cache_dir).exists() for u in links):
            _open_session(client, min_interval_s)
        for url in links:
            page = fetch.get(url, cache_dir, min_interval_s, client=client, decode=_decode)
            prov = parse_normattiva_article(page, url)
            if prov is not None:
                provisions.append(prov)
    return provisions
