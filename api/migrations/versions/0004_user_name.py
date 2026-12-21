"""Store the account name without assigning names to existing users.

Revision ID: 0004_user_name
Revises: 0003_r2_artifacts
"""
from alembic import op
import sqlalchemy as sa

revision = "0004_user_name"
down_revision = "0003_r2_artifacts"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("name", sa.String(120), nullable=True))


def downgrade():
    op.drop_column("users", "name")
