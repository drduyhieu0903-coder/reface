"""Live canvas document and operation log."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0007_canvas_live"
down_revision = "0006_canvas_sharing"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("canvas_docs",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("seq", sa.BigInteger(), nullable=False),
        sa.Column("marks", postgresql.JSONB(), nullable=False),
        sa.Column("flushed_seq", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))
    op.create_table("canvas_ops",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("seq", sa.BigInteger(), primary_key=True),
        sa.Column("actor_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("op", postgresql.JSONB(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))


def downgrade():
    op.drop_table("canvas_ops")
    op.drop_table("canvas_docs")
