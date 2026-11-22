"""Baseline schema: articles, embeddings, topic checkpoints, shift signals, LLM call ledger.

See docs/schema.md for what each table holds and which step writes it.

Revision ID: 0001
Revises:
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "articles",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("url", sa.Text, nullable=False, unique=True),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("body", sa.Text, nullable=False),
        sa.Column("clean_text", sa.Text),
        sa.Column("content_hash", sa.Text, nullable=False),
        _created_at(),
    )
    op.create_index("ix_articles_published_at", "articles", ["published_at"])
    op.create_index("ix_articles_content_hash", "articles", ["content_hash"])

    # The vector column has no fixed dimension so that the embedding model stays configurable.
    # Approximate-nearest-neighbour indexes need one and are added per model when needed.
    op.create_table(
        "article_embeddings",
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("model_name", sa.Text, primary_key=True),
        sa.Column("embedding", Vector(), nullable=False),
        _created_at(),
    )

    op.create_table(
        "topic_checkpoints",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("run_name", sa.Text, nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("params", JSONB, nullable=False),
        sa.Column("model_state", sa.LargeBinary, nullable=False),
        _created_at(),
        sa.UniqueConstraint("run_name", "period_end"),
        sa.CheckConstraint("period_start < period_end", name="ck_topic_checkpoints_period"),
    )

    op.create_table(
        "topic_states",
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("topic_id", sa.Integer, primary_key=True),
        sa.Column("article_count", sa.Integer, nullable=False),
        sa.Column("centroid", Vector()),
        sa.Column("keywords", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("label", sa.Text),
        sa.CheckConstraint("article_count >= 0", name="ck_topic_states_article_count"),
    )

    op.create_table(
        "shift_signals",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("topic_id", sa.Integer, nullable=False),
        sa.Column("signal_type", sa.Text, nullable=False),
        sa.Column("score", sa.Double, nullable=False),
        sa.Column("attribution", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        _created_at(),
        sa.CheckConstraint(
            "signal_type IN ('birth', 'death', 'volume', 'drift')",
            name="ck_shift_signals_signal_type",
        ),
    )
    op.create_index(
        "ix_shift_signals_checkpoint_topic", "shift_signals", ["checkpoint_id", "topic_id"]
    )

    op.create_table(
        "llm_calls",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("provider", sa.Text, nullable=False),
        sa.Column("model", sa.Text, nullable=False),
        sa.Column("prompt_version", sa.Text, nullable=False),
        sa.Column("purpose", sa.Text, nullable=False),
        sa.Column("input_tokens", sa.Integer, nullable=False),
        sa.Column("output_tokens", sa.Integer, nullable=False),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=False, server_default="0"),
        _created_at(),
        sa.CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0 AND cost_usd >= 0",
            name="ck_llm_calls_non_negative",
        ),
    )


def downgrade() -> None:
    op.drop_table("llm_calls")
    op.drop_table("shift_signals")
    op.drop_table("topic_states")
    op.drop_table("topic_checkpoints")
    op.drop_table("article_embeddings")
    op.drop_table("articles")
    # The vector extension stays installed: it may predate this schema or be owned by another
    # role, and leaving it in place is harmless.
