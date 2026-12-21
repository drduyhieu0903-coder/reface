"""Name historical reconstructions that have no project name.

Revision ID: 0005_project_names
Revises: 0004_user_name
"""
from alembic import op

revision = "0005_project_names"
down_revision = "0004_user_name"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        UPDATE reconstruction_jobs
        SET payload = jsonb_set(payload, '{project_name}', to_jsonb(
            'Bản quét ' || to_char((created_at AT TIME ZONE 'UTC') + interval '7 hours', 'DD/MM')
            || ' · ' || upper(left(id, 8))
        ))
        WHERE coalesce(payload->>'project_name', '') !~ '[^[:space:]]'
    """)


def downgrade():
    # Generated project names are valid data on the preceding application version.
    pass
