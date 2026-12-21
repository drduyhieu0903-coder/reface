"""Email-based canvas sharing and durable audit.

Revision ID: 0006_canvas_sharing
Revises: 0005_project_names
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0006_canvas_sharing"
down_revision = "0005_project_names"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "canvas_shares",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("email", sa.String(320), primary_key=True),
        sa.Column("role", sa.String(8), nullable=False),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("role IN ('viewer','editor')", name="ck_canvas_shares_role"),
    )
    op.create_index("ix_canvas_shares_email", "canvas_shares", ["email"])
    op.create_table(
        "share_audit",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.String(32), nullable=False),
        sa.Column("actor_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("actor_email", sa.String(320), nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("detail", postgresql.JSONB()),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_share_audit_job_at", "share_audit", ["job_id", "at"])


def downgrade():
    op.drop_index("ix_share_audit_job_at", table_name="share_audit")
    op.drop_index("ix_canvas_shares_email", table_name="canvas_shares")
    op.drop_table("share_audit")
    op.drop_table("canvas_shares")
