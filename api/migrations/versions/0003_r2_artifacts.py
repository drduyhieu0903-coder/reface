"""Track object-storage location and state for job artifacts.

Revision ID: 0003_r2_artifacts
Revises: 0002_reconstruction_metadata
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_r2_artifacts"
down_revision = "0002_reconstruction_metadata"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("job_artifacts", sa.Column("storage_backend", sa.String(16), nullable=False, server_default="local"))
    op.add_column("job_artifacts", sa.Column("bucket", sa.String(255), nullable=True))
    op.add_column("job_artifacts", sa.Column("object_key", sa.String(1024), nullable=True))
    op.add_column("job_artifacts", sa.Column("sha256", sa.String(64), nullable=True))
    op.add_column("job_artifacts", sa.Column("content_type", sa.String(255), nullable=True))
    op.add_column("job_artifacts", sa.Column("storage_state", sa.String(16), nullable=False, server_default="local"))
    op.add_column("job_artifacts", sa.Column("last_error", sa.String(128), nullable=True))
    op.create_index(
        "ix_job_artifacts_storage_state", "job_artifacts", ["storage_state"],
        postgresql_where=sa.text("storage_state IN ('uploading', 'error', 'delete_pending')"),
    )
    # Existing rows keep their bytes on disk: no automatic, unverifiable upload.


def downgrade():
    op.drop_index("ix_job_artifacts_storage_state", table_name="job_artifacts")
    for column in ("last_error", "storage_state", "content_type", "sha256", "object_key", "bucket", "storage_backend"):
        op.drop_column("job_artifacts", column)
