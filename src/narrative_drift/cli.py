"""Command-line entry point: `narrative-drift`."""

import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import sqlalchemy as sa
from huggingface_hub.errors import GatedRepoError
from pydantic import ValidationError

from narrative_drift import __version__, db, demo, embed, keywords
from narrative_drift.config import Settings
from narrative_drift.ingest import ingest
from narrative_drift.llm import ledger, providers
from narrative_drift.llm.briefing import run_briefings
from narrative_drift.llm.calls import CallReport, LLMRunError
from narrative_drift.llm.interpret import run_interpretations, run_user_interpretations
from narrative_drift.llm.labels import run_labels
from narrative_drift.signals import store as signal_store
from narrative_drift.signals.detect import SIGNAL_TYPES, SignalConfig
from narrative_drift.signals.run import SignalRunError, format_table, run_signals
from narrative_drift.sources import techcrunch
from narrative_drift.topics import quality
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.periods import Period
from narrative_drift.topics.run import TopicRunError, run_topics
from narrative_drift.update import BRIEFING, INTERPRET, LABEL, LLM_STEPS, UpdateError, update_run
from narrative_drift.user_topics import store as user_topic_store
from narrative_drift.user_topics.run import SIGNAL_TYPES as USER_SIGNAL_TYPES
from narrative_drift.user_topics.run import (
    UserTopicConfig,
    UserTopicRunError,
    run_user_topics,
)
from narrative_drift.user_topics.run import format_table as format_user_topics

logger = logging.getLogger(__name__)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _port(value: str) -> int:
    number = int(value)
    if not 0 < number < 65536:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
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

    embed_parser = commands.add_parser(
        "embed", help="compute sentence embeddings for articles without one"
    )
    embed_parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=embed.BATCH_SIZE,
        metavar="N",
        help="articles per batch and commit (default: %(default)s)",
    )
    embed_parser.add_argument("--limit", type=_positive_int, metavar="N", help="stop after N")

    keywords_parser = commands.add_parser(
        "keywords", help="extract keyword text for articles without one"
    )
    keywords_parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=keywords.BATCH_SIZE,
        metavar="N",
        help="articles per batch and commit (default: %(default)s)",
    )
    keywords_parser.add_argument("--limit", type=_positive_int, metavar="N", help="stop after N")

    topics_parser = commands.add_parser("topics", help="run and inspect the streaming topic model")
    topic_commands = topics_parser.add_subparsers(
        dest="topics_command", required=True, metavar="COMMAND"
    )
    topics_run = topic_commands.add_parser(
        "run", help="process complete periods, resuming from the run's latest checkpoint"
    )
    topics_run.add_argument(
        "--run", default="default", metavar="NAME", help="run name (default: %(default)s)"
    )
    topics_run.add_argument(
        "--period",
        type=Period,
        choices=list(Period),
        default=Period.WEEK,
        help="period length (default: %(default)s)",
    )
    topics_run.add_argument(
        "--since",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="first day of a new run (default: the first day with prepared articles)",
    )
    topics_run.add_argument(
        "--until",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="last day, inclusive (default: the last day with prepared articles)",
    )
    topics_quality = topic_commands.add_parser(
        "quality", help="print cluster-quality metrics for every checkpoint of a run"
    )
    topics_quality.add_argument(
        "--run", default="default", metavar="NAME", help="run name (default: %(default)s)"
    )

    signals_parser = commands.add_parser("signals", help="detect and list shift signals")
    signal_commands = signals_parser.add_subparsers(
        dest="signals_command", required=True, metavar="COMMAND"
    )
    signals_run = signal_commands.add_parser(
        "run", help="detect signals for every checkpoint of a run not yet processed"
    )
    signals_run.add_argument(
        "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
    )
    signals_run.add_argument(
        "--recompute",
        action="store_true",
        help="delete the run's signals and detect them again from its first checkpoint",
    )
    signals_list = signal_commands.add_parser("list", help="print the signals of a run")
    signals_list.add_argument(
        "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
    )
    signals_list.add_argument(
        "--type",
        dest="types",
        action="append",
        choices=SIGNAL_TYPES,
        help="only signals of this type; repeat for several",
    )

    user_topics_parser = commands.add_parser(
        "user-topics", help="compute and list the results of user-defined topics"
    )
    user_topic_commands = user_topics_parser.add_subparsers(
        dest="user_topics_command", required=True, metavar="COMMAND"
    )
    user_topics_run = user_topic_commands.add_parser(
        "run", help="recompute every user topic's matches, states and shifts in a run"
    )
    user_topics_list = user_topic_commands.add_parser(
        "list", help="print the user topics with their results in a run"
    )
    for user_topics_command in (user_topics_run, user_topics_list):
        user_topics_command.add_argument(
            "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
        )

    label_parser = commands.add_parser(
        "label", help="generate missing topic labels of a run with an LLM"
    )
    _add_llm_arguments(label_parser)
    interpret_parser = commands.add_parser(
        "interpret", help="generate missing shift interpretations of a run with an LLM"
    )
    _add_llm_arguments(interpret_parser)
    interpret_parser.add_argument(
        "--type",
        dest="types",
        action="append",
        choices=SIGNAL_TYPES,
        help="only signals of this type; repeat for several (default: all)",
    )
    interpret_parser.add_argument(
        "--user-topics",
        action="store_true",
        help="interpret the shifts of user topics instead (types: "
        + ", ".join(USER_SIGNAL_TYPES)
        + ")",
    )
    interpret_parser.add_argument(
        "--regenerate",
        action="store_true",
        help="request the signals already interpreted again and replace their interpretations",
    )

    briefing_parser = commands.add_parser(
        "briefing", help="generate missing daily briefings of a run with an LLM"
    )
    _add_llm_arguments(briefing_parser)
    briefing_parser.add_argument(
        "--since",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="first day, inclusive (default: the first day of the run's latest period)",
    )
    briefing_parser.add_argument(
        "--until",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="last day, inclusive (default: the last day of the run's latest period)",
    )
    briefing_parser.add_argument(
        "--regenerate",
        action="store_true",
        help="request the days already briefed again and replace their briefings",
    )

    update_parser = commands.add_parser(
        "update",
        help="continue a run from its saved state with the days after its latest checkpoint",
    )
    _add_llm_arguments(update_parser)
    update_parser.add_argument(
        "--until",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="last day, inclusive (default: the last day with prepared articles, at most "
        "yesterday in UTC)",
    )
    update_parser.add_argument(
        f"--{LABEL}", action="store_true", help="then label the new topics with an LLM"
    )
    update_parser.add_argument(
        f"--{INTERPRET}", action="store_true", help="then interpret the new shifts with an LLM"
    )
    update_parser.add_argument(
        f"--{BRIEFING}",
        action="store_true",
        help="then write the daily briefings since the run's last one with an LLM",
    )

    llm_parser = commands.add_parser("llm", help="inspect the LLM call ledger")
    llm_commands = llm_parser.add_subparsers(dest="llm_command", required=True, metavar="COMMAND")
    llm_commands.add_parser("costs", help="print calls, tokens and cost per provider and model")

    eval_parser = commands.add_parser(
        "eval", help="evaluate a run: known-event recall, cluster quality, labelled samples"
    )
    eval_commands = eval_parser.add_subparsers(
        dest="eval_command", required=True, metavar="COMMAND"
    )
    eval_report = eval_commands.add_parser(
        "report", help="write the evaluation report of a run (Markdown and figures)"
    )
    eval_report.add_argument(
        "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
    )
    eval_report.add_argument(
        "--events",
        type=Path,
        default=Path("eval/events.yaml"),
        metavar="FILE",
        help="known events (default: %(default)s)",
    )
    eval_report.add_argument(
        "--lag-min",
        type=int,
        default=0,
        metavar="DAYS",
        help="lag window start, in days from the event (default: %(default)s)",
    )
    eval_report.add_argument(
        "--lag-max",
        type=int,
        default=7,
        metavar="DAYS",
        help="lag window end, in days from the event (default: %(default)s)",
    )
    eval_report.add_argument(
        "--labels",
        type=Path,
        default=Path("eval/labels"),
        metavar="DIR",
        help="directory of the labelled sample, if any (default: %(default)s)",
    )
    eval_report.add_argument(
        "--out",
        type=Path,
        default=Path("eval/report"),
        metavar="DIR",
        help="output directory (default: %(default)s)",
    )
    eval_sample = eval_commands.add_parser(
        "sample", help="export a random sample of shifts and topic labels to judge"
    )
    eval_sample.add_argument(
        "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
    )
    eval_sample.add_argument(
        "--out",
        type=Path,
        default=Path("eval/labels"),
        metavar="DIR",
        help="output directory (default: %(default)s)",
    )
    eval_sample.add_argument(
        "--shifts", type=int, default=150, metavar="N", help="shifts (default: %(default)s)"
    )
    eval_sample.add_argument(
        "--topics", type=int, default=50, metavar="N", help="topic labels (default: %(default)s)"
    )
    eval_sample.add_argument("--seed", type=int, default=42, help="(default: %(default)s)")
    eval_sample.add_argument(
        "--overwrite", action="store_true", help="replace existing files, judgements included"
    )
    eval_score = eval_commands.add_parser("score", help="summarise a filled labelled sample")
    eval_score.add_argument(
        "--labels",
        type=Path,
        default=Path("eval/labels"),
        metavar="DIR",
        help="directory of the labelled sample (default: %(default)s)",
    )

    demo_parser = commands.add_parser(
        "demo", help="load the synthetic demo corpus and run every pipeline step on it, offline"
    )
    demo_parser.add_argument(
        "--fixture",
        type=Path,
        default=demo.FIXTURE_DIR,
        metavar="DIR",
        help="directory with the corpus and its recorded LLM replies (default: %(default)s)",
    )

    serve_parser = commands.add_parser("serve", help="serve the read-only HTTP API")
    serve_parser.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: %(default)s)"
    )
    serve_parser.add_argument(
        "--port", type=_port, default=8000, help="port to listen on (default: %(default)s)"
    )

    return parser


def _add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run", default="default", metavar="NAME", help="topic run name (default: %(default)s)"
    )
    parser.add_argument(
        "--provider",
        choices=providers.PROVIDERS,
        help="LLM backend (default: NARRATIVE_DRIFT_LLM_PROVIDER, else replay)",
    )
    parser.add_argument(
        "--model", help="model name (default: NARRATIVE_DRIFT_LLM_MODEL, else the backend's)"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="also write every reply to the replay directory (ollama or openrouter only)",
    )
    parser.add_argument("--limit", type=_positive_int, metavar="N", help="stop after N requests")


def _provider(args: argparse.Namespace, settings: Settings) -> providers.Provider:
    key = settings.openrouter_api_key
    provider = providers.make_provider(
        args.provider or settings.llm_provider,
        args.model or settings.llm_model,
        replay_dir=settings.llm_replay_dir,
        ollama_url=settings.ollama_url,
        timeout=settings.llm_timeout_seconds,
        openrouter_api_key=key.get_secret_value() if key else None,
        record=args.record,
    )
    logger.info("provider %s, model %s", provider.name, provider.model)
    return provider


def _llm(parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings) -> None:
    engine = sa.create_engine(settings.database_url)
    try:
        if args.command == "llm":
            with engine.connect() as conn:
                print(ledger.format_costs(ledger.cost_summary(conn)))
            return
        provider = _provider(args, settings)
        if args.command == "label":
            report = run_labels(engine, args.run, provider, limit=args.limit)
            _log_report("labels", report)
        elif args.command == "briefing":
            report = run_briefings(
                engine,
                args.run,
                provider,
                args.since,
                args.until,
                regenerate=args.regenerate,
                limit=args.limit,
            )
            _log_report("briefings", report)
        elif args.user_topics:
            report = run_user_interpretations(
                engine,
                args.run,
                provider,
                args.types or list(USER_SIGNAL_TYPES),
                limit=args.limit,
                regenerate=args.regenerate,
            )
            _log_report("user-topic interpretations", report)
        else:
            report = run_interpretations(
                engine,
                args.run,
                provider,
                args.types or list(SIGNAL_TYPES),
                limit=args.limit,
                regenerate=args.regenerate,
            )
            _log_report("interpretations", report)
    except (LLMRunError, providers.ProviderConfigError, providers.ProviderUnavailable) as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    finally:
        engine.dispose()


def _log_report(what: str, report: CallReport) -> None:
    logger.info(
        "%s: %d stored, %d failed, %d already present, %d not eligible",
        what,
        report.stored,
        report.failed,
        report.existing,
        report.skipped,
    )


def _embed(args: argparse.Namespace, settings: Settings) -> None:
    revision = embed.resolve_revision(settings.embedding_model, settings.embedding_revision)
    encoder = embed.SentenceTransformerEncoder(
        settings.embedding_model, revision, settings.embedding_max_tokens
    )
    engine = sa.create_engine(settings.database_url)
    done = 0
    try:
        for done in embed.embed_articles(
            engine, encoder, settings.embedding_model, args.batch_size, args.limit
        ):
            logger.info("embedded %d articles", done)
    finally:
        engine.dispose()
    logger.info("done: %d articles embedded with %s", done, settings.embedding_model)


def _keywords(args: argparse.Namespace, settings: Settings) -> None:
    engine = sa.create_engine(settings.database_url)
    done = 0
    try:
        for done in keywords.extract_keywords(engine, args.batch_size, args.limit):
            logger.info("extracted keywords for %d articles", done)
    finally:
        engine.dispose()
    logger.info("done: keyword text for %d articles", done)


def _topics(parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings) -> None:
    engine = sa.create_engine(settings.database_url)
    try:
        if args.topics_command == "run":
            if args.since and args.until and args.since > args.until:
                parser.error("--since must not be after --until")
            report = run_topics(
                engine,
                args.run,
                args.period,
                settings.embedding_model,
                TopicModelConfig(),
                args.since,
                args.until,
            )
            logger.info(
                "processed %d periods (%d empty skipped): %d articles, %d outliers",
                report.periods,
                report.empty_periods,
                report.articles,
                report.outliers,
            )
        elif args.topics_command == "quality":
            rows = quality.run_quality(engine, args.run)
            if not rows:
                parser.exit(1, f"narrative-drift: run {args.run!r} has no checkpoints\n")
            print(quality.format_table(rows))
    except TopicRunError as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    finally:
        engine.dispose()


def _signals(parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings) -> None:
    engine = sa.create_engine(settings.database_url)
    try:
        if args.signals_command == "run":
            report = run_signals(engine, args.run, SignalConfig(), args.recompute)
            counts = ", ".join(f"{report.signals[t]} {t}" for t in SIGNAL_TYPES)
            logger.info("processed %d checkpoints: %s", report.checkpoints, counts)
        elif args.signals_command == "list":
            with engine.connect() as conn:
                if not signal_store.run_checkpoints(conn, args.run):
                    parser.exit(1, f"narrative-drift: run {args.run!r} has no checkpoints\n")
                rows = signal_store.list_signals(conn, args.run, args.types)
            print(format_table(rows))
    except SignalRunError as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    finally:
        engine.dispose()


def _user_topics(
    parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings
) -> None:
    engine = sa.create_engine(settings.database_url)
    try:
        if args.user_topics_command == "run":
            report = run_user_topics(engine, args.run, UserTopicConfig(), SignalConfig())
            counts = ", ".join(f"{report.signals[t]} {t}" for t in USER_SIGNAL_TYPES)
            logger.info(
                "computed %d user topics: %d matched articles, %s",
                report.topics,
                report.matched,
                counts,
            )
        else:
            with engine.connect() as conn:
                if not signal_store.run_checkpoints(conn, args.run):
                    parser.exit(1, f"narrative-drift: run {args.run!r} has no checkpoints\n")
                topics = user_topic_store.list_topics(conn)
                results = user_topic_store.run_results(conn, args.run)
            print(format_user_topics(topics, results))
    except UserTopicRunError as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    finally:
        engine.dispose()


def _update(parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings) -> None:
    steps = tuple(step for step in LLM_STEPS if getattr(args, step))
    engine = sa.create_engine(settings.database_url)
    try:
        report = update_run(
            engine,
            args.run,
            settings.embedding_model,
            TopicModelConfig(),
            SignalConfig(),
            UserTopicConfig(),
            args.until,
            _provider(args, settings) if steps else None,
            steps,
            args.limit,
        )
        logger.info("run %r is processed up to %s", args.run, report.last_day)
    except (
        UpdateError,
        TopicRunError,
        SignalRunError,
        UserTopicRunError,
        LLMRunError,
        providers.ProviderConfigError,
        providers.ProviderUnavailable,
    ) as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    finally:
        engine.dispose()


def _eval(parser: argparse.ArgumentParser, args: argparse.Namespace, settings: Settings) -> None:
    # Imported here: matplotlib is only needed for the report.
    from narrative_drift.evaluation import labels
    from narrative_drift.evaluation.events import EventFileError, load_events
    from narrative_drift.evaluation.metrics import LagWindow
    from narrative_drift.evaluation.report import ReportError, build_report, write_report

    if args.eval_command == "score":
        try:
            shifts = labels.score_shifts(args.labels / labels.SHIFTS_FILE)
            topic_labels = labels.score_topic_labels(args.labels / labels.TOPIC_LABELS_FILE)
        except labels.SampleError as error:
            parser.exit(1, f"narrative-drift: {error}\n")
        print(labels.format_scores(shifts, topic_labels))
        return
    engine = sa.create_engine(settings.database_url)
    try:
        if args.eval_command == "sample":
            shifts, topics = labels.export_sample(
                engine, args.run, args.out, args.shifts, args.topics, args.seed, args.overwrite
            )
            logger.info("wrote %d shifts and %d topic labels to %s", shifts, topics, args.out)
        else:
            if args.lag_min > args.lag_max:
                parser.error("--lag-min must not exceed --lag-max")
            events = load_events(args.events)
            report = build_report(
                engine,
                args.run,
                events,
                args.events.as_posix(),
                LagWindow(args.lag_min, args.lag_max),
                args.labels,
            )
            logger.info("wrote %s", write_report(report, args.out))
    except (EventFileError, ReportError, labels.SampleError) as error:
        parser.exit(1, f"narrative-drift: {error}\n")
    except FileNotFoundError as error:
        parser.exit(1, f"narrative-drift: {error.filename} does not exist\n")
    finally:
        engine.dispose()


def _serve(args: argparse.Namespace, settings: Settings) -> None:
    # Imported here: the other commands do not need the web stack.
    import uvicorn

    from narrative_drift.api.app import create_app

    ui_dir: Path | None = settings.ui_dir
    if (settings.ui_dir / "index.html").is_file():
        logger.info("serving the UI from %s at /ui/", settings.ui_dir)
    else:
        logger.info("no UI build in %s; serving the API only", settings.ui_dir)
        ui_dir = None
    engine = sa.create_engine(settings.database_url, pool_pre_ping=True)
    try:
        uvicorn.run(
            create_app(engine, settings.api_cors_origins, ui_dir),
            host=args.host,
            port=args.port,
            log_level="info",
        )
    finally:
        engine.dispose()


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
    elif args.command == "embed":
        try:
            _embed(args, settings)
        except embed.EmbeddingSetupError as error:
            parser.exit(1, f"narrative-drift: {error}\n")
    elif args.command == "keywords":
        _keywords(args, settings)
    elif args.command == "topics":
        _topics(parser, args, settings)
    elif args.command == "signals":
        _signals(parser, args, settings)
    elif args.command == "user-topics":
        _user_topics(parser, args, settings)
    elif args.command == "update":
        _update(parser, args, settings)
    elif args.command in ("label", "interpret", "briefing", "llm"):
        if args.command == "briefing" and args.since and args.until and args.since > args.until:
            parser.error("--since must not be after --until")
        if args.command == "interpret" and args.user_topics:
            unknown = sorted(set(args.types or []) - set(USER_SIGNAL_TYPES))
            if unknown:
                parser.error(f"user topics have no {', '.join(unknown)} signals")
        _llm(parser, args, settings)
    elif args.command == "eval":
        _eval(parser, args, settings)
    elif args.command == "demo":
        engine = sa.create_engine(settings.database_url)
        try:
            demo.run_demo(engine, args.fixture)
        finally:
            engine.dispose()
    elif args.command == "serve":
        _serve(args, settings)
    return 0
