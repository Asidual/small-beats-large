"""Command-line entry point: `uv run sbl <stage> ...`."""

import typer

from sbl import __version__

app = typer.Typer(no_args_is_help=True, help="Small beats large pipeline.")


def _version(value: bool) -> None:
    if value:
        typer.echo(f"sbl {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show version and exit."
    ),
) -> None:
    """Small beats large pipeline."""


sources_app = typer.Typer(no_args_is_help=True, help="Collect public source material.")
app.add_typer(sources_app, name="sources")


@sources_app.command("faq")
def sources_faq() -> None:
    """Collect questions from official public Q&A pages into data/sources/faq/."""
    from collections import Counter

    from sbl.data import write_jsonl
    from sbl.manifest import write_manifest
    from sbl.paths import REPO_ROOT, sbl_home
    from sbl.sources.faq import collect

    cands = collect(sbl_home() / "raw" / "faq")
    out_dir = REPO_ROOT / "data" / "sources" / "faq"
    out = out_dir / "candidates.jsonl"
    write_jsonl(out, cands)
    counts = Counter((c.source, c.lang) for c in cands)
    write_manifest(
        out_dir,
        "sources-faq",
        [],
        [out],
        {"counts": {f"{s}/{lang}": n for (s, lang), n in counts.items()}},
    )
    for (source, lang), n in sorted(counts.items()):
        typer.echo(f"{source:28s} {lang}  {n}")
    typer.echo(f"total {len(cands)}")
