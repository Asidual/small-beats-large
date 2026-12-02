from pathlib import Path

from sbl.sources.legal import normattiva_article_links, parse_eurlex, parse_normattiva_article

FIX = Path(__file__).parent / "fixtures" / "legal"


def read(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def test_parse_eurlex_articles():
    provs = parse_eurlex(read("ai_act_en_art26_27.html"), "ai_act", "en", "https://x")
    assert [p.ref for p in provs] == ["art_26", "art_27", "annex_iii"]  # recitals left out
    art26 = provs[0]
    assert art26.act == "ai_act" and art26.lang == "en"
    assert art26.title == "Obligations of deployers of high-risk AI systems"
    assert art26.text.startswith("1. Deployers of high-risk AI systems shall take")
    assert "Article" not in art26.text.splitlines()[0]
    assert "\xa0" not in art26.text
    assert "fundamental rights impact assessment" in provs[1].title.lower()


def test_normattiva_links_in_force_only():
    links = normattiva_article_links(read("normattiva_act.html"))
    ids = [link.split("art.idArticolo=")[1].split("&")[0] for link in links]
    assert ids == ["1", "3", "19", "2"]
    art19 = links[2]
    assert "art.versione=3" in art19 and "imUpdate=true" not in art19
    assert all(link.startswith("https://www.normattiva.it/atto/caricaArticolo?") for link in links)
    assert "&amp;" not in links[0]


def test_parse_normattiva():
    art1 = parse_normattiva_article(read("normattiva_art1.html"), "https://n/1")
    assert art1 is not None
    assert (art1.act, art1.lang, art1.ref) == ("it_ai_law", "it", "art_1")
    assert art1.title == "Finalità e ambito di applicazione"
    assert art1.text.startswith("1. La presente legge reca principi")
    art3 = parse_normattiva_article(read("normattiva_art3.html"), "https://n/3")
    assert art3 is not None and art3.title == "Principi generali"


def test_parse_normattiva_not_an_article():
    assert parse_normattiva_article("<html><body>Errore</body></html>", "u") is None


def test_parse_eurlex_annex():
    provs = parse_eurlex(read("ai_act_en_art26_27.html"), "ai_act", "en", "https://x")
    annex = provs[-1]
    assert annex.ref == "annex_iii"
    assert annex.title == "High-risk AI systems referred to in Article 6(2)"
    assert "Employment, workers" in annex.text


def test_parse_eurlex_skips_correlation_tables():
    page = (
        '<div id="anx_III"><p class="oj-doc-ti">ANNEX III</p>'
        '<p class="oj-doc-ti">CORRELATION TABLE</p><p>x</p></div>'
    )
    assert parse_eurlex(page, "nis2", "en", "u") == []
