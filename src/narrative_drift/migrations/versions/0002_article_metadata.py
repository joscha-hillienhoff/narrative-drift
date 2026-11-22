"""Article metadata from the source and the normalised title used for de-duplication.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("articles", sa.Column("description", sa.Text))
    for name in ("categories", "keywords"):
        op.add_column(
            "articles",
            sa.Column(name, ARRAY(sa.Text), nullable=False, server_default=sa.text("'{}'")),
        )
    # No server default: the key is computed in Python at ingestion. The column is NOT NULL
    # because nothing wrote to `articles` before this revision.
    op.add_column("articles", sa.Column("title_key", sa.Text, nullable=False))
    op.create_index("ix_articles_title_key", "articles", ["title_key"])


def downgrade() -> None:
    op.drop_index("ix_articles_title_key", table_name="articles")
    for name in ("title_key", "keywords", "categories", "description"):
        op.drop_column("articles", name)
