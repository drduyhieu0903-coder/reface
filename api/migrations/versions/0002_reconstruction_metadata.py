"""Reconstruction, artifact and per-user calibration metadata (no media blobs).

Revision ID: 0002_reconstruction_metadata
Revises: 0001_accounts
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_reconstruction_metadata"
down_revision = "0001_accounts"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "reconstruction_jobs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_reconstruction_jobs_status", "reconstruction_jobs", ["status"])
    op.create_index("ix_reconstruction_owner_created", "reconstruction_jobs", ["owner_id", "created_at"])
    op.create_table(
        "job_artifacts",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("relative_path", sa.String(1024), primary_key=True),
        sa.Column("name", sa.String(512), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("present", sa.Boolean(), nullable=False),
    )
    op.create_table(
        "camera_profiles",
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "legacy_storage_imports",
        sa.Column("storage_key", sa.String(64), primary_key=True),
        sa.Column("imported_jobs", sa.Integer(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table("legacy_storage_imports")
    op.drop_table("camera_profiles")
    op.drop_table("job_artifacts")
    op.drop_index("ix_reconstruction_owner_created", table_name="reconstruction_jobs")
    op.drop_index("ix_reconstruction_jobs_status", table_name="reconstruction_jobs")
    op.drop_table("reconstruction_jobs")
