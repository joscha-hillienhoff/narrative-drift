"""Command-line entry point: `narrative-drift`."""

import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import sqlalchemy as sa
from huggingface_hub.errors import GatedRepoError
from pydantic import ValidationError

from narrative_drift import __version__, db
from narrative_drift.config import Settings
from narrative_drift.ingest import ingest
from narrative_drift.sources import techcrunch

logger = logging.getLogger(__name__)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="narrative-drift",
        description="Detect narrative shifts in a stream of news articles.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    db_parser = commands.add_parser("db", help="manage the database schema")
    db_commands = db_parser.add_subparsers(dest="db_command", required=True, metavar="COMMAND")

    upgrade = db_commands.add_parser("upgrade", help="apply migrations up to a revision")
    upgrade.add_argument("revision", nargs="?", default="head", help="target (default: head)")

    downgrade = db_commands.add_parser("downgrade", help="revert migrations down to a revision")
    downgrade.add_argument("revision", help='target, e.g. "-1" or "base"')

    ingest_parser = commands.add_parser("ingest", help="load articles into the database")
    sources = ingest_parser.add_subparsers(dest="source", required=True, metavar="SOURCE")

    tc = sources.add_parser("techcrunch", help=f"the Hugging Face dataset {techcrunch.DATASET_ID}")
    tc.add_argument(
        "--since",
        type=date.fromisoformat,
        default=techcrunch.DEFAULT_SINCE,
        metavar="YYYY-MM-DD",
        help="first publication day, inclusive (default: %(default)s)",
    )
    tc.add_argument(
        "--until",
        type=date.fromisoformat,
        default=techcrunch.DEFAULT_UNTIL,
        metavar="YYYY-MM-DD",
        help="last publication day, inclusive (default: %(default)s)",
    )
    tc.add_argument(
        "--limit",
        type=_positive_int,
        metavar="N",
        help="keep only the N earliest articles of the date range",
    )
    tc.add_argument(
        "--data-dir",
        type=Path,
        metavar="DIR",
        help="read the dataset's Parquet files from DIR instead of downloading them",
    )

    return parser


def _ingest_techcrunch(
    parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings
) -> None:
    if args.since > args.until:
        parser.error("--since must not be after --until")
    if args.data_dir is None:
        try:
            data_dir = techcrunch.download(settings.techcrunch_revision)
        except GatedRepoError:
            parser.exit(
                1,
                f"narrative-drift: no access to {techcrunch.DATASET_ID}. Request access on "
                f"https://huggingface.co/datasets/{techcrunch.DATASET_ID}, then log in with "
                "`hf auth login` or set HF_TOKEN.\n",
            )
    else:
        data_dir = args.data_dir
    articles, loaded = techcrunch.load_articles(
        techcrunch.parquet_files(data_dir), args.since, args.until, args.limit
    )
    logger.info(
        "read %d rows: %d incomplete, %d published %s to %s, %d selected",
        loaded.rows,
        loaded.incomplete,
        loaded.in_range,
        args.since,
        args.until,
        len(articles),
    )

    engine = sa.create_engine(settings.database_url)
    try:
        report = ingest(engine, articles)
    finally:
        engine.dispose()
    logger.info(
        "skipped %d duplicates (%d by URL, %d by title, %d by content) and %d empty",
        report.duplicate_url + report.duplicate_title + report.duplicate_content,
        report.duplicate_url,
        report.duplicate_title,
        report.duplicate_content,
        report.empty,
    )
    logger.info("inserted %d articles", report.inserted)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # INFO for this package and migrations only; HTTP clients log every request at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("narrative_drift", "alembic"):
        logging.getLogger(name).setLevel(logging.INFO)

    try:
        settings = Settings()
    except ValidationError as error:
        parser.exit(2, f"narrative-drift: invalid settings (see .env.example)\n{error}\n")

    if args.command == "db":
        if args.db_command == "upgrade":
            db.upgrade(settings.database_url, args.revision)
        elif args.db_command == "downgrade":
            db.downgrade(settings.database_url, args.revision)
    elif args.command == "ingest" and args.source == "techcrunch":
        _ingest_techcrunch(parser, args, settings)
    return 0
