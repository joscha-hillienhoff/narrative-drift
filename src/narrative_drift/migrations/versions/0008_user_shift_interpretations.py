"""Interpretations of user-topic shifts, shaped like those of the detected topics' shifts.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "user_topic_shift_interpretations",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("user_topic_signals.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("before_summary", sa.Text, nullable=False),
        sa.Column("after_summary", sa.Text, nullable=False),
        sa.Column("classification", sa.Text, nullable=False),
        sa.Column("justification", sa.Text, nullable=False),
        sa.Column("term_coverage", sa.Double),
        sa.Column("coverage_disagreements", sa.Integer, nullable=False),
        sa.Column("low_grounding", sa.Boolean, nullable=False),
        sa.Column("grounding", JSONB, nullable=False),
        sa.Column("llm_call_id", sa.BigInteger, sa.ForeignKey("llm_calls.id"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "classification IN ('content_shift', 'narrative_shift', 'volume_change')",
            name="ck_user_topic_shift_interpretations_classification",
        ),
        sa.CheckConstraint(
            "term_coverage BETWEEN 0 AND 1",
            name="ck_user_topic_shift_interpretations_term_coverage",
        ),
    )

    op.create_table(
        "user_topic_shift_interpretation_articles",
        sa.Column(
            "signal_id",
            sa.BigInteger,
            sa.ForeignKey("user_topic_shift_interpretations.signal_id", ondelete="CASCADE"),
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
    op.drop_table("user_topic_shift_interpretation_articles")
    op.drop_table("user_topic_shift_interpretations")
