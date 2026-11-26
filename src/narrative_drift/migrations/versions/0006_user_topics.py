"""User-defined topics: their definitions, and per run their matched articles, states and shifts.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _user_topic_fk() -> sa.Column:
    return sa.Column(
        "user_topic_id",
        sa.BigInteger,
        sa.ForeignKey("user_topics.id", ondelete="CASCADE"),
        nullable=False,
    )


def _checkpoint_fk(name: str, nullable: bool = False) -> sa.Column:
    return sa.Column(
        name,
        sa.BigInteger,
        sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
        nullable=nullable,
    )


def _timestamp(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def upgrade() -> None:
    op.create_table(
        "user_topics",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("name", sa.Text, nullable=False, unique=True),
        sa.Column("description", sa.Text, nullable=False, server_default=""),
        sa.Column("keywords", ARRAY(sa.Text), nullable=False),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        sa.CheckConstraint("cardinality(keywords) > 0", name="ck_user_topics_keywords"),
    )

    op.create_table(
        "user_topic_runs",
        sa.Column(
            "user_topic_id",
            sa.BigInteger,
            sa.ForeignKey("user_topics.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("run_name", sa.Text, primary_key=True),
        sa.Column("keyword_articles", sa.Integer, nullable=False),
        sa.Column("matched_articles", sa.Integer, nullable=False),
        sa.Column("threshold", sa.Double),
        sa.Column("params", JSONB, nullable=False),
        _timestamp("computed_at"),
    )

    op.create_table(
        "user_topic_articles",
        _user_topic_fk(),
        _checkpoint_fk("checkpoint_id"),
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("distance", sa.Double, nullable=False),
        sa.Column("keyword_hit", sa.Boolean, nullable=False),
        sa.PrimaryKeyConstraint("user_topic_id", "checkpoint_id", "article_id"),
    )
    op.create_index("ix_user_topic_articles_article", "user_topic_articles", ["article_id"])

    op.create_table(
        "user_topic_states",
        _user_topic_fk(),
        _checkpoint_fk("checkpoint_id"),
        sa.Column("article_count", sa.Integer, nullable=False),
        sa.Column("window_articles", sa.Integer, nullable=False),
        sa.Column("mean_distance", sa.Double),
        sa.Column("keywords", JSONB, nullable=False),
        sa.PrimaryKeyConstraint("user_topic_id", "checkpoint_id"),
    )

    op.create_table(
        "user_topic_signals",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        _user_topic_fk(),
        _checkpoint_fk("checkpoint_id"),
        _checkpoint_fk("last_checkpoint_id"),
        _checkpoint_fk("reference_checkpoint_id", nullable=True),
        sa.Column("signal_type", sa.Text, nullable=False),
        sa.Column("score", sa.Double, nullable=False),
        sa.Column("details", JSONB, nullable=False),
        sa.UniqueConstraint(
            "user_topic_id",
            "checkpoint_id",
            "signal_type",
            name="uq_user_topic_signals_topic_checkpoint_type",
        ),
        sa.CheckConstraint(
            "signal_type IN ('volume', 'drift')", name="ck_user_topic_signals_signal_type"
        ),
    )

    op.create_table(
        "user_topic_signal_articles",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("user_topic_signals.id", ondelete="CASCADE"),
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

    op.create_table(
        "user_topic_signal_keywords",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("user_topic_signals.id", ondelete="CASCADE"),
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
            name="ck_user_topic_signal_keywords_change",
        ),
    )


def downgrade() -> None:
    op.drop_table("user_topic_signal_keywords")
    op.drop_table("user_topic_signal_articles")
    op.drop_table("user_topic_signals")
    op.drop_table("user_topic_states")
    op.drop_table("user_topic_articles")
    op.drop_table("user_topic_runs")
    op.drop_table("user_topics")
