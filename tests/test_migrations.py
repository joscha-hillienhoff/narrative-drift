from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory

from narrative_drift import db

pytestmark = pytest.mark.db

TABLES = {
    "articles",
    "article_embeddings",
    "topic_checkpoints",
    "topic_states",
    "shift_signals",
    "llm_calls",
    "topic_assignments",
    "signal_checkpoints",
    "shift_signal_articles",
    "shift_signal_keywords",
    "topic_labels",
    "shift_interpretations",
    "shift_interpretation_articles",
    "daily_briefings",
    "daily_briefing_items",
}


@pytest.fixture
def engine(test_database_url: str) -> Iterator[sa.Engine]:
    db.downgrade(test_database_url, "base")
    engine = sa.create_engine(test_database_url)
    yield engine
    engine.dispose()
    db.downgrade(test_database_url, "base")


def _tables(engine: sa.Engine) -> set[str]:
    return set(sa.inspect(engine).get_table_names()) - {"alembic_version"}


def test_single_head() -> None:
    script = ScriptDirectory.from_config(db.alembic_config("postgresql://unused"))
    assert len(script.get_heads()) == 1


def test_upgrade_creates_schema_and_downgrade_removes_it(
    engine: sa.Engine, test_database_url: str
) -> None:
    assert _tables(engine) == set()

    db.upgrade(test_database_url)
    assert _tables(engine) == TABLES

    db.downgrade(test_database_url, "base")
    assert _tables(engine) == set()

    # A second cycle proves the downgrade left nothing behind that blocks a re-upgrade.
    db.upgrade(test_database_url)
    assert _tables(engine) == TABLES


def test_schema_accepts_a_full_chain_of_rows(engine: sa.Engine, test_database_url: str) -> None:
    db.upgrade(test_database_url)
    with engine.begin() as conn:
        article_id = conn.execute(
            sa.text(
                "INSERT INTO articles "
                "(source, url, title, title_key, published_at, body, content_hash) "
                "VALUES ('synthetic', 'https://example.org/a/1', 'Synthetic title', "
                "'synthetic title', '2026-01-05T09:00:00Z', 'Synthetic body.', 'hash-1') "
                "RETURNING id"
            )
        ).scalar_one()
        conn.execute(
            sa.text(
                "INSERT INTO article_embeddings (article_id, model_name, embedding) "
                "VALUES (:id, 'synthetic-model', '[0.1, 0.2, 0.3]')"
            ),
            {"id": article_id},
        )
        checkpoint_id = conn.execute(
            sa.text(
                "INSERT INTO topic_checkpoints "
                "(run_name, period_start, period_end, params, model_state) "
                "VALUES ('test', '2026-01-01', '2026-01-08', '{}', '\\x00') RETURNING id"
            )
        ).scalar_one()
        conn.execute(
            sa.text(
                "INSERT INTO topic_states (checkpoint_id, topic_id, article_count, centroid) "
                "VALUES (:id, 1, 1, '[0.1, 0.2, 0.3]')"
            ),
            {"id": checkpoint_id},
        )
        signal_id = conn.execute(
            sa.text(
                "INSERT INTO shift_signals "
                "(checkpoint_id, last_checkpoint_id, topic_id, signal_type, score) "
                "VALUES (:id, :id, 1, 'birth', 1.0) RETURNING id"
            ),
            {"id": checkpoint_id},
        ).scalar_one()
        conn.execute(
            sa.text(
                "INSERT INTO shift_signal_articles (signal_id, article_id, rank, distance) "
                "VALUES (:signal, :article, 1, 0.5)"
            ),
            {"signal": signal_id, "article": article_id},
        )
        conn.execute(
            sa.text(
                "INSERT INTO shift_signal_keywords (signal_id, term, change, weight_after, "
                "rank_after) VALUES (:signal, 'bread', 'entered', 0.4, 1)"
            ),
            {"signal": signal_id},
        )
        conn.execute(
            sa.text("INSERT INTO signal_checkpoints (checkpoint_id, params) VALUES (:id, '{}')"),
            {"id": checkpoint_id},
        )
        conn.execute(
            sa.text(
                "INSERT INTO llm_calls "
                "(provider, model, prompt_version, purpose, input_tokens, output_tokens) "
                "VALUES ('replay', 'synthetic-model', 'v1', 'topic_label', 10, 5)"
            )
        )

        distance = conn.execute(
            sa.text("SELECT embedding <-> '[0.1, 0.2, 0.3]' FROM article_embeddings")
        ).scalar_one()
        assert distance == pytest.approx(0.0)

        briefing_id = conn.execute(
            sa.text(
                "INSERT INTO daily_briefings (checkpoint_id, day, headline, news_overview, "
                "shifts_summary, outliers_summary, article_count, outlier_count, "
                "unknown_references, low_grounding, llm_call_id) "
                "VALUES (:id, '2026-01-05', 'h', 'n', 's', 'o', 1, 0, 0, false, "
                "(SELECT id FROM llm_calls)) RETURNING id"
            ),
            {"id": checkpoint_id},
        ).scalar_one()
        conn.execute(
            sa.text(
                "INSERT INTO daily_briefing_items (briefing_id, kind, rank, topic_id, signal_id, "
                "article_id, article_count, cited) VALUES "
                "(:b, 'topic', 1, 1, NULL, NULL, 1, true), "
                "(:b, 'shift', 1, NULL, :signal, NULL, NULL, true), "
                "(:b, 'outlier', 1, NULL, NULL, :article, NULL, false)"
            ),
            {"b": briefing_id, "signal": signal_id, "article": article_id},
        )
        with pytest.raises(sa.exc.IntegrityError, match="ck_daily_briefing_items_kind"):  # noqa: SIM117
            with conn.begin_nested():
                conn.execute(
                    sa.text(
                        "INSERT INTO daily_briefing_items (briefing_id, kind, rank, topic_id, "
                        "cited) VALUES (:b, 'shift', 2, 1, true)"
                    ),
                    {"b": briefing_id},
                )

        # Deleting a checkpoint removes its topic states and signals with their attribution, and
        # its daily briefings.
        conn.execute(sa.text("DELETE FROM topic_checkpoints"))
        for table in (
            "topic_states",
            "shift_signals",
            "shift_signal_articles",
            "shift_signal_keywords",
            "signal_checkpoints",
            "daily_briefings",
            "daily_briefing_items",
        ):
            assert conn.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one() == 0


def test_unknown_signal_type_is_rejected(engine: sa.Engine, test_database_url: str) -> None:
    db.upgrade(test_database_url)
    with pytest.raises(sa.exc.IntegrityError, match="ck_shift_signals_signal_type"):  # noqa: SIM117
        with engine.begin() as conn:
            checkpoint_id = conn.execute(
                sa.text(
                    "INSERT INTO topic_checkpoints "
                    "(run_name, period_start, period_end, params, model_state) "
                    "VALUES ('test', '2026-01-01', '2026-01-08', '{}', '\\x00') RETURNING id"
                )
            ).scalar_one()
            conn.execute(
                sa.text(
                    "INSERT INTO shift_signals "
                    "(checkpoint_id, last_checkpoint_id, topic_id, signal_type, score) "
                    "VALUES (:id, :id, 1, 'unknown', 1.0)"
                ),
                {"id": checkpoint_id},
            )
