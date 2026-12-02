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


@sources_app.command("legal")
def sources_legal() -> None:
    """Collect the articles of the four acts into data/sources/legal/provisions.jsonl."""
    from collections import Counter

    from sbl.data import write_jsonl
    from sbl.manifest import write_manifest
    from sbl.paths import REPO_ROOT, sbl_home
    from sbl.sources.legal import collect

    provs = collect(sbl_home() / "raw" / "legal")
    out_dir = REPO_ROOT / "data" / "sources" / "legal"
    out = out_dir / "provisions.jsonl"
    write_jsonl(out, provs)
    counts = Counter((p.act, p.lang) for p in provs)
    write_manifest(
        out_dir,
        "sources-legal",
        [],
        [out],
        {"counts": {f"{a}/{lang}": n for (a, lang), n in counts.items()}},
    )
    for (act, lang), n in sorted(counts.items()):
        typer.echo(f"{act:10s} {lang}  {n}")
    typer.echo(f"total {len(provs)}")


@app.command("prefill")
def prefill_cmd(
    endpoint: str = typer.Option(..., help="Endpoint name from configs/endpoints.yaml."),
    sample: int = typer.Option(210, help="Number of questions (test + dev public items)."),
    seed: int = typer.Option(13),
) -> None:
    """Pre-fill labels for a sample of public questions → data/labelling/public_review.yaml."""
    from collections import Counter

    from sbl.data import read_jsonl
    from sbl.llm import load_endpoints, served_model
    from sbl.manifest import write_manifest
    from sbl.paths import REPO_ROOT
    from sbl.prefill import prefill, sample_candidates, write_review_file
    from sbl.sources.faq import FaqCandidate

    cand_path = REPO_ROOT / "data" / "sources" / "faq" / "candidates.jsonl"
    out = REPO_ROOT / "data" / "labelling" / "public_review.yaml"
    if out.exists():
        raise typer.BadParameter(f"{out} already exists; it may hold your labels. Move it first.")
    ep = load_endpoints(REPO_ROOT / "configs" / "endpoints.yaml")[endpoint]
    guide = (REPO_ROOT / "docs" / "labelling-guide.md").read_text(encoding="utf-8")
    picked = sample_candidates(read_jsonl(cand_path, FaqCandidate), sample, seed)
    rows = prefill(picked, ep, guide)
    write_review_file(out, rows)
    failed = sum(1 for r in rows if r["intent"] is None)
    write_manifest(
        out.parent,
        "prefill",
        [cand_path],
        [out],
        {
            "endpoint": ep.model_dump(mode="json"),
            "served": served_model(ep),
            "sample": sample,
            "seed": seed,
            "failed": failed,
        },
    )
    typer.echo(f"{len(rows)} rows, {failed} failed; languages {Counter(r['lang'] for r in rows)}")


testset_app = typer.Typer(no_args_is_help=True, help="Check, build and freeze the test set.")
app.add_typer(testset_app, name="testset")

_LABELLING = "data/labelling"


def _labelling_paths(public: str | None, author: str | None):
    from pathlib import Path

    from sbl.paths import REPO_ROOT

    return (
        Path(public) if public else REPO_ROOT / _LABELLING / "public_review.yaml",
        Path(author) if author else REPO_ROOT / _LABELLING / "author_items.yaml",
    )


@testset_app.command("check")
def testset_check(
    public: str = typer.Option(None, help="Default: data/labelling/public_review.yaml."),
    author: str = typer.Option(None, help="Default: data/labelling/author_items.yaml."),
) -> None:
    """List every labelling problem with the item id and the rule broken."""
    from sbl.testset import check

    problems = check(*_labelling_paths(public, author))
    for p in problems:
        typer.echo(p)
    if problems:
        typer.echo(f"{len(problems)} problem(s)")
        raise typer.Exit(1)
    typer.echo("no problems")


@testset_app.command("build")
def testset_build(
    public: str = typer.Option(None, help="Default: data/labelling/public_review.yaml."),
    author: str = typer.Option(None, help="Default: data/labelling/author_items.yaml."),
    out: str = typer.Option(None, help="Output root. Default: data/."),
    dev_public_n: int = typer.Option(40, help="Public items moved to the dev set."),
    seed: int = typer.Option(13),
) -> None:
    """Build data/testset/test.v1.jsonl, data/devset/dev_public.v1.jsonl and cells.md."""
    from pathlib import Path

    from sbl.paths import REPO_ROOT
    from sbl.testset import BuildError, build

    try:
        report = build(
            *_labelling_paths(public, author),
            Path(out) if out else REPO_ROOT / "data",
            dev_public_n=dev_public_n,
            seed=seed,
        )
    except BuildError as e:
        for p in e.problems:
            typer.echo(p)
        typer.echo(f"{len(e.problems)} problem(s); nothing written")
        raise typer.Exit(1) from None
    for k, v in report.items():
        typer.echo(f"{k}: {v}")


@testset_app.command("freeze")
def testset_freeze() -> None:
    """Record the hashes of the test set and public dev set in data/testset/FROZEN (once)."""
    from sbl.freeze import freeze
    from sbl.paths import REPO_ROOT

    digest = freeze(REPO_ROOT / "data" / "testset")
    typer.echo(f"frozen: {digest}")
    typer.echo("Commit data/testset and data/devset now; later stages check the commit.")


generate_app = typer.Typer(no_args_is_help=True, help="Generate synthetic examples.")
app.add_typer(generate_app, name="generate")


@generate_app.command("pilot")
def generate_pilot(
    endpoint: str = typer.Option(..., help="Endpoint name from configs/endpoints.yaml."),
    n: int = typer.Option(100, help="Number of examples to plan."),
    per_call: int = typer.Option(10, help="Examples requested per call."),
    seed: int = typer.Option(13),
) -> None:
    """Pilot generation → data/synthetic/pilot/<endpoint>.jsonl (resumes if interrupted)."""
    from collections import Counter

    from sbl.data import Item, read_jsonl
    from sbl.freeze import NotFrozen
    from sbl.generate import generate, plan_cells
    from sbl.llm import load_endpoints
    from sbl.paths import REPO_ROOT
    from sbl.sources.legal import Provision

    ep = load_endpoints(REPO_ROOT / "configs" / "endpoints.yaml")[endpoint]
    provisions = read_jsonl(
        REPO_ROOT / "data" / "sources" / "legal" / "provisions.jsonl", Provision
    )
    out = REPO_ROOT / "data" / "synthetic" / "pilot" / f"{endpoint}.jsonl"
    try:
        generate(ep, plan_cells(n, seed), provisions, out, per_call=per_call)
    except NotFrozen as e:
        typer.echo(f"Not generating: {e}")
        raise typer.Exit(1) from None
    items = read_jsonl(out, Item)
    typer.echo(f"{len(items)} items in {out.relative_to(REPO_ROOT).as_posix()}")
    typer.echo(f"intents {dict(Counter(it.gold.intent for it in items))}")


@app.command("dedup")
def dedup_cmd(
    cands: str = typer.Option(..., help="Candidate items (JSONL), e.g. a generation output."),
    out: str = typer.Option(..., help="Where to write the kept items (JSONL)."),
    refs: list[str] = typer.Option(  # noqa: B008
        None, help="Reference files. Default: the test set and the public dev set."
    ),
    embed_endpoint: str = typer.Option(
        None, help="Embedding endpoint; n-gram check only if unset."
    ),
    jaccard: float = typer.Option(0.5, help="Character 5-gram Jaccard threshold."),
    cosine: float = typer.Option(0.90, help="Embedding cosine threshold."),
) -> None:
    """Drop candidates that are near-duplicates of test or dev items."""
    from pathlib import Path

    from sbl.dedup import run
    from sbl.llm import load_endpoints
    from sbl.paths import REPO_ROOT

    ref_paths = (
        [Path(r) for r in refs]
        if refs
        else [
            REPO_ROOT / "data" / "testset" / "test.v1.jsonl",
            REPO_ROOT / "data" / "devset" / "dev_public.v1.jsonl",
        ]
    )
    ep = None
    if embed_endpoint:
        ep = load_endpoints(REPO_ROOT / "configs" / "endpoints.yaml")[embed_endpoint]
    report = run(Path(cands), ref_paths, Path(out), ep, jaccard, cosine)
    typer.echo(" ".join(f"{k}={v}" for k, v in report["counts"].items()))
    if ep is None:
        typer.echo("note: embedding check skipped (no --embed-endpoint); paraphrases not caught")


devset_app = typer.Typer(no_args_is_help=True, help="Synthetic dev set and few-shot examples.")
app.add_typer(devset_app, name="devset")


@devset_app.command("build")
def devset_build(
    pool: list[str] = typer.Option(..., help="Deduplicated pilot items (JSONL); repeatable."),  # noqa: B008
    n_dev: int = typer.Option(60),
    n_fewshot: int = typer.Option(10),
    seed: int = typer.Option(13),
    dev_out: str = typer.Option(None, help="Default: data/devset/dev_synth.v1.jsonl."),
    fewshot_out: str = typer.Option(None, help="Default: prompts/fewshot.v1.jsonl."),
) -> None:
    """Pick the synthetic dev items and the few-shot examples from the pilot pool."""
    from pathlib import Path

    from sbl.devset import FewShotError, build
    from sbl.paths import REPO_ROOT

    dev_path = Path(dev_out) if dev_out else REPO_ROOT / "data" / "devset" / "dev_synth.v1.jsonl"
    shots_path = Path(fewshot_out) if fewshot_out else REPO_ROOT / "prompts" / "fewshot.v1.jsonl"
    try:
        report = build([Path(p) for p in pool], dev_path, shots_path, n_dev, n_fewshot, seed)
    except (FewShotError, FileExistsError, ValueError) as e:
        typer.echo(f"Not built: {e}")
        raise typer.Exit(1) from None
    for k, v in report.items():
        typer.echo(f"{k}: {v}")


eval_app = typer.Typer(no_args_is_help=True, help="Run and score evaluation configurations.")
app.add_typer(eval_app, name="eval")


@eval_app.command("run")
def eval_run(
    config: str = typer.Option(..., help="Configuration YAML, e.g. configs/eval/<name>.yaml."),
    split: str = typer.Option("dev", help="dev or test."),
    out: str = typer.Option(None, help="Default: results/<split>/<config name>.jsonl."),
    final: bool = typer.Option(False, "--final", help="Required for the test split (run once)."),
) -> None:
    """Ask the configured model every item of a split; resumes if interrupted."""
    from pathlib import Path

    from sbl.evaluate.run import EvalAborted, load_config, load_split, run
    from sbl.freeze import NotFrozen
    from sbl.llm import QuotaExhausted
    from sbl.paths import REPO_ROOT

    if split not in ("dev", "test"):
        typer.echo(f"Unknown split {split!r}: use dev or test.")
        raise typer.Exit(2)
    if split == "test" and not final:
        typer.echo("The test split is run once, at the end: pass --final to confirm.")
        raise typer.Exit(2)
    cfg = load_config(Path(config))
    out_path = Path(out) if out else REPO_ROOT / "results" / split / f"{cfg.name}.jsonl"
    try:
        items = load_split(split)
        run(cfg, items, out_path)
    except (NotFrozen, FileNotFoundError) as e:
        typer.echo(f"Not run: {e}")
        raise typer.Exit(1) from None
    except (EvalAborted, QuotaExhausted) as e:
        typer.echo(f"Stopped, rerun to resume: {e}")
        raise typer.Exit(1) from None
    typer.echo(f"{len(items)} items → {out_path}")
