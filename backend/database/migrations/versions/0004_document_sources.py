"""Identify documents imported from ecommerce integrations."""

import sqlalchemy as sa
from alembic import op


revision = "0004_document_sources"
down_revision = "0003_chat_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("integration_id", sa.Uuid()))
    op.add_column("documents", sa.Column("external_document_id", sa.Text()))
    op.create_foreign_key(
        op.f("fk_documents_store_id_integration_id_integrations"),
        "documents", "integrations", ["store_id", "integration_id"], ["store_id", "id"],
    )
    op.create_unique_constraint(
        op.f("uq_documents_integration_id_external_document_id"), "documents", ["integration_id", "external_document_id"],
    )
    op.create_check_constraint(
        op.f("ck_documents_complete_source"), "documents", "(integration_id IS NULL) = (external_document_id IS NULL)",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_documents_complete_source"), "documents", type_="check")
    op.drop_constraint(op.f("uq_documents_integration_id_external_document_id"), "documents", type_="unique")
    op.drop_constraint(op.f("fk_documents_store_id_integration_id_integrations"), "documents", type_="foreignkey")
    op.drop_column("documents", "external_document_id")
    op.drop_column("documents", "integration_id")
