"""Shift-signal episodes and parameters, attributed articles and keywords, processed checkpoints.

Replaces the JSON `attribution` column of `shift_signals`, which nothing wrote yet, with the
tables `shift_signal_articles` and `shift_signal_keywords`.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _checkpoint_fk(name: str, nullable: bool) -> sa.Column:
    return sa.Column(
        name,
        sa.BigInteger,
        sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
        nullable=nullable,
    )


def upgrade() -> None:
    op.create_table(
        "signal_checkpoints",
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("params", JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )

    op.drop_column("shift_signals", "attribution")
    # Nothing wrote to `shift_signals` before this revision, so NOT NULL needs no default.
    op.add_column("shift_signals", _checkpoint_fk("last_checkpoint_id", nullable=False))
    op.add_column("shift_signals", _checkpoint_fk("reference_checkpoint_id", nullable=True))
    op.add_column(
        "shift_signals",
        sa.Column("details", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    )
    op.create_unique_constraint(
        "uq_shift_signals_checkpoint_topic_type",
        "shift_signals",
        ["checkpoint_id", "topic_id", "signal_type"],
    )
    op.drop_index("ix_shift_signals_checkpoint_topic", table_name="shift_signals")

    op.create_table(
        "shift_signal_articles",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("shift_signals.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("rank", sa.Integer, nullable=False),
        sa.Column("distance", sa.Double, nullable=False),
        sa.Column("displacement", sa.Double),
    )
    op.create_index("ix_shift_signal_articles_article", "shift_signal_articles", ["article_id"])

    op.create_table(
        "shift_signal_keywords",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("shift_signals.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("term", sa.Text, primary_key=True),
        sa.Column("change", sa.Text, nullable=False),
        sa.Column("weight_before", sa.Double),
        sa.Column("weight_after", sa.Double),
        sa.Column("rank_before", sa.Integer),
        sa.Column("rank_after", sa.Integer),
        sa.CheckConstraint(
            "change IN ('entered', 'left', 'rose', 'fell')",
            name="ck_shift_signal_keywords_change",
        ),
    )


def downgrade() -> None:
    op.drop_table("shift_signal_keywords")
    op.drop_table("shift_signal_articles")
    op.create_index(
        "ix_shift_signals_checkpoint_topic", "shift_signals", ["checkpoint_id", "topic_id"]
    )
    op.drop_constraint("uq_shift_signals_checkpoint_topic_type", "shift_signals")
    for name in ("details", "reference_checkpoint_id", "last_checkpoint_id"):
        op.drop_column("shift_signals", name)
    op.add_column(
        "shift_signals",
        sa.Column("attribution", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    )
    op.drop_table("signal_checkpoints")
