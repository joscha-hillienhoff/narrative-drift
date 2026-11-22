"""Keyword text of articles, topic status and macro cluster, and per-article topic assignments.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("articles", sa.Column("keyword_text", sa.Text))

    op.add_column(
        "topic_states",
        sa.Column("status", sa.Text, nullable=False, server_default="active"),
    )
    op.create_check_constraint(
        "ck_topic_states_status", "topic_states", "status IN ('active', 'retired')"
    )
    op.add_column("topic_states", sa.Column("macro_id", sa.Integer))

    op.create_table(
        "topic_assignments",
        sa.Column(
            "checkpoint_id",
            sa.BigInteger,
            sa.ForeignKey("topic_checkpoints.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("topic_id", sa.Integer),
        sa.Column("distance", sa.Double),
    )
    op.create_index(
        "ix_topic_assignments_checkpoint_topic",
        "topic_assignments",
        ["checkpoint_id", "topic_id"],
    )
    op.create_index("ix_topic_assignments_article", "topic_assignments", ["article_id"])


def downgrade() -> None:
    op.drop_table("topic_assignments")
    op.drop_column("topic_states", "macro_id")
    op.drop_constraint("ck_topic_states_status", "topic_states")
    op.drop_column("topic_states", "status")
    op.drop_column("articles", "keyword_text")
