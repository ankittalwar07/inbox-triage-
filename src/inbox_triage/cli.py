"""CLI entry points.

At the checkpoint (after step 5) only `classify-sample` is wired up — it
runs Stage 1 against N real unread threads and prints the results, so you
can sanity-check the classifier before authorizing Stages 2-3.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .agent import classify_thread
from .gmail_client import fetch_unread_threads

load_dotenv()

console = Console()


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Debug logging.")
def cli(verbose: bool) -> None:
    """inbox-triage — daily Gmail triage."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


@cli.command("classify-sample")
@click.option("--n", default=10, show_default=True, help="How many unread threads to classify.")
@click.option(
    "--since-hours",
    default=24,
    show_default=True,
    help="Look back this many hours for unread threads.",
)
def classify_sample(n: int, since_hours: int) -> None:
    """Step-5 verification: classify N unread threads and print the table.

    Stops short of drafting — that's Stage 2, after the review checkpoint.
    """
    since = datetime.now(tz=timezone.utc) - timedelta(hours=since_hours)
    console.log(f"Fetching unread threads since {since.isoformat()} ...")
    threads = fetch_unread_threads(since=since, max_threads=n)
    if not threads:
        console.print("[yellow]No unread threads found.[/yellow]")
        return
    console.log(f"Got {len(threads)} threads. Classifying ...")

    table = Table(title=f"Classification — {len(threads)} threads")
    table.add_column("Subject", overflow="fold", max_width=40)
    table.add_column("From", overflow="fold", max_width=24)
    table.add_column("Label", style="bold")
    table.add_column("Conf", justify="right")
    table.add_column("Action", overflow="fold", max_width=28)
    table.add_column("Why", overflow="fold", max_width=40)

    for t in threads:
        try:
            r = classify_thread(t)
        except Exception as e:
            console.print(f"[red]Failed on {t.thread_id}: {e}[/red]")
            continue
        table.add_row(
            t.subject[:80],
            t.sender[:40],
            r.classification,
            f"{r.confidence:.2f}",
            r.suggested_action,
            r.reasoning,
        )

    console.print(table)


if __name__ == "__main__":
    cli()
