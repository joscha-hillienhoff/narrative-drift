"""Daily briefings: one LLM-written briefing per run and day, with the inputs it was built from.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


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
            "signal_id", sa.BigInteger, sa.ForeignKey("shift_signals.id", ondelete="CASCADE")
        ),
        sa.Column("article_id", sa.BigInteger, sa.ForeignKey("articles.id", ondelete="CASCADE")),
        sa.Column("article_count", sa.Integer),
        sa.Column("cited", sa.Boolean, nullable=False),
        sa.CheckConstraint(
            "(kind = 'topic' AND topic_id IS NOT NULL AND article_count IS NOT NULL"
            " AND signal_id IS NULL AND article_id IS NULL)"
            " OR (kind = 'shift' AND signal_id IS NOT NULL AND topic_id IS NULL"
            " AND article_id IS NULL AND article_count IS NULL)"
            " OR (kind = 'outlier' AND article_id IS NOT NULL AND topic_id IS NULL"
            " AND signal_id IS NULL AND article_count IS NULL)",
            name="ck_daily_briefing_items_kind",
        ),
        sa.CheckConstraint("rank >= 1", name="ck_daily_briefing_items_rank"),
    )


def downgrade() -> None:
    op.drop_table("daily_briefing_items")
    op.drop_table("daily_briefings")
