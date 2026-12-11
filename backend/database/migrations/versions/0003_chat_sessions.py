"""Add persistent chat sessions and idempotent widget messages."""

import sqlalchemy as sa
from alembic import op


revision = "0003_chat_sessions"
down_revision = "0002_create_agent_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("store_id", sa.Uuid(), sa.ForeignKey("stores.id"), nullable=False),
        sa.Column("visitor_id", sa.Uuid(), nullable=False),
        sa.Column("integration_id", sa.Uuid()),
        sa.Column("external_customer_id", sa.Text()),
        sa.Column("customer_name", sa.Text()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["store_id", "integration_id"], ["integrations.store_id", "integrations.id"]
        ),
        sa.CheckConstraint(
            "(integration_id IS NULL) = (external_customer_id IS NULL)",
            name="complete_customer_identity",
        ),
    )
    op.create_index("ix_chat_sessions_store_id", "chat_sessions", ["store_id"])
    op.create_index("ix_chat_sessions_expires_at", "chat_sessions", ["expires_at"])
    op.add_column("messages", sa.Column("client_message_id", sa.Uuid()))
    op.create_unique_constraint(
        "uq_messages_conversation_id_client_message_id",
        "messages",
        ["conversation_id", "client_message_id"],
    )
    op.create_index(
        "ix_conversations_store_id_visitor_id_last_message_at",
        "conversations",
        ["store_id", "visitor_id", "last_message_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_conversations_store_id_visitor_id_last_message_at", table_name="conversations")
    op.drop_constraint("uq_messages_conversation_id_client_message_id", "messages", type_="unique")
    op.drop_column("messages", "client_message_id")
    op.drop_table("chat_sessions")
