"""Daily briefings: one LLM-written briefing per run and day, with the inputs it was built from,
among them user topics and their shifts.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _set(n: int) -> str:
    """SQL: exactly `n` of an item's reference columns are set."""
    return (
        "num_nonnulls(topic_id, user_topic_id, signal_id, shift_checkpoint_id, signal_type,"
        f" article_id, article_count) = {n}"
    )


def upgrade() -> None:
    op.create_table(
        "daily_briefings",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("day", sa.Date, nullable=False),
        sa.Column("headline", sa.Text, nullable=False),
        sa.Column("news_overview", sa.Text, nullable=False),
        sa.Column("shifts_summary", sa.Text, nullable=False),
        sa.Column("outliers_summary", sa.Text, nullable=False),
        sa.Column("article_count", sa.Integer, nullable=False),
        sa.Column("outlier_count", sa.Integer, nullable=False),
        sa.Column("unknown_references", sa.Integer, nullable=False),
        sa.Column("low_grounding", sa.Boolean, nullable=False),
        sa.Column("llm_call_id", sa.BigInteger, sa.ForeignKey("llm_calls.id"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("checkpoint_id", "day", name="uq_daily_briefings_checkpoint_day"),
        sa.CheckConstraint(
            "article_count >= 0 AND outlier_count >= 0 AND unknown_references >= 0",
            name="ck_daily_briefings_counts",
        ),
    )

    op.create_table(
        "daily_briefing_items",
        sa.Column(
            "briefing_id",
            sa.BigInteger,
            sa.ForeignKey("daily_briefings.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("kind", sa.Text, primary_key=True),
        sa.Column("rank", sa.Integer, primary_key=True),
        sa.Column("topic_id", sa.Integer),
        sa.Column(
            "user_topic_id", sa.BigInteger, sa.ForeignKey("user_topics.id", ondelete="CASCADE")
        ),
        sa.Column(
            "signal_id", sa.BigInteger, sa.ForeignKey("shift_signals.id", ondelete="CASCADE")
        ),
        # A user-topic shift is kept by its natural key, since recomputing a user topic
        # replaces its signals.
        sa.Column(
            "shift_checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
        ),
        sa.Column("signal_type", sa.Text),
        sa.Column("article_id", sa.BigInteger, sa.ForeignKey("articles.id", ondelete="CASCADE")),
        sa.Column("article_count", sa.Integer),
        sa.Column("cited", sa.Boolean, nullable=False),
        # Each kind sets exactly its own reference columns.
        sa.CheckConstraint(
            "CASE kind"
            f" WHEN 'topic' THEN {_set(2)} AND topic_id IS NOT NULL AND article_count IS NOT NULL"
            f" WHEN 'user_topic' THEN {_set(2)} AND user_topic_id IS NOT NULL"
            " AND article_count IS NOT NULL"
            f" WHEN 'shift' THEN {_set(1)} AND signal_id IS NOT NULL"
            f" WHEN 'user_shift' THEN {_set(3)} AND user_topic_id IS NOT NULL"
            " AND shift_checkpoint_id IS NOT NULL AND signal_type IS NOT NULL"
            f" WHEN 'outlier' THEN {_set(1)} AND article_id IS NOT NULL"
            " ELSE false END",
            name="ck_daily_briefing_items_kind",
        ),
        sa.CheckConstraint("rank >= 1", name="ck_daily_briefing_items_rank"),
    )


def downgrade() -> None:
    op.drop_table("daily_briefing_items")
    op.drop_table("daily_briefings")
