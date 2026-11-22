"""Command-line entry point: `narrative-drift`."""

import argparse
import logging
from collections.abc import Sequence

from pydantic import ValidationError

from narrative_drift import __version__, db
from narrative_drift.config import Settings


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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        settings = Settings()
    except ValidationError as error:
        parser.exit(2, f"narrative-drift: invalid settings (see .env.example)\n{error}\n")

    if args.db_command == "upgrade":
        db.upgrade(settings.database_url, args.revision)
    elif args.db_command == "downgrade":
        db.downgrade(settings.database_url, args.revision)
    return 0
