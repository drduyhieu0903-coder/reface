"""Version history for reconstruction canvases."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0008_canvas_versions"
down_revision = "0007_canvas_live"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "canvas_versions",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("reason", sa.String(16), nullable=False),
        sa.Column("detail", postgresql.JSONB()),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_by_name", sa.String(120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("files_from", sa.Integer()),
        sa.Column("marks", postgresql.JSONB(), nullable=False),
        sa.Column("doc_seq", sa.BigInteger(), nullable=False),
        sa.Column("saved_at", sa.String(32)),
    )


def downgrade():
    op.drop_table("canvas_versions")
