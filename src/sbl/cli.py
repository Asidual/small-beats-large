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
