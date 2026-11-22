"""LLM layer: topic labels, shift interpretations with their article summaries, ledger details.

Replaces the `label` column of `topic_states`, which nothing wrote yet, with the table
`topic_labels`. The ledger `llm_calls` gains latency and cache hits, and its cost may be unknown
for a paid call whose provider did not report one.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _llm_call_fk() -> sa.Column:
    return sa.Column("llm_call_id", sa.BigInteger, sa.ForeignKey("llm_calls.id"), nullable=False)


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )


def upgrade() -> None:
    op.add_column(
        "llm_calls",
        sa.Column("latency_ms", sa.Double, nullable=False, server_default="0"),
    )
    op.add_column(
        "llm_calls",
        sa.Column("cache_hit", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.alter_column("llm_calls", "cost_usd", nullable=True, server_default=None)

    op.drop_column("topic_states", "label")
    op.create_table(
        "topic_labels",
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("topic_id", sa.Integer, primary_key=True),
        sa.Column("label", sa.Text, nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("keywords", JSONB, nullable=False),
        _llm_call_fk(),
        _created_at(),
    )

    op.create_table(
        "shift_interpretations",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("shift_signals.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("summary", sa.Text),
        sa.Column("before_summary", sa.Text),
        sa.Column("after_summary", sa.Text),
        sa.Column("classification", sa.Text),
        sa.Column("justification", sa.Text),
        sa.Column("term_coverage", sa.Double),
        sa.Column("coverage_disagreements", sa.Integer),
        sa.Column("low_grounding", sa.Boolean),
        sa.Column("grounding", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        _llm_call_fk(),
        _created_at(),
        sa.CheckConstraint(
            "classification IN ('content_shift', 'narrative_shift', 'volume_change')",
            name="ck_shift_interpretations_classification",
        ),
        sa.CheckConstraint(
            "term_coverage BETWEEN 0 AND 1", name="ck_shift_interpretations_term_coverage"
        ),
    )

    op.create_table(
        "shift_interpretation_articles",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("shift_interpretations.signal_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("summary", sa.Text, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("shift_interpretation_articles")
    op.drop_table("shift_interpretations")
    op.drop_table("topic_labels")
    op.add_column("topic_states", sa.Column("label", sa.Text))
    # Calls without a reported cost cannot keep NULL under the old NOT NULL column.
    op.execute("UPDATE llm_calls SET cost_usd = 0 WHERE cost_usd IS NULL")
    op.alter_column("llm_calls", "cost_usd", nullable=False, server_default="0")
    op.drop_column("llm_calls", "cache_hit")
    op.drop_column("llm_calls", "latency_ms")
