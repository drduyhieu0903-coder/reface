"""Opt-in read-only links for completed canvases."""
from alembic import op
import sqlalchemy as sa

revision = "0009_canvas_public_links"
down_revision = "0008_canvas_versions"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "canvas_public_links",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("token", sa.String(43), nullable=False, unique=True),
    )


def downgrade():
    op.drop_table("canvas_public_links")
