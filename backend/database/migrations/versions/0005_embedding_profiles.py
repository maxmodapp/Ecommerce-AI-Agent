"""Store an independent vector index for each embedding model and revision."""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector


revision = "0005_embedding_profiles"
down_revision = "0004_document_sources"
branch_labels = None
depends_on = None

PRODUCT_FIELDS = (
    "indexed_text", "content_hash", "embedding_model", "embedding_model_revision", "embedding",
)
OLD_CHUNK_KEY = "uq_document_chunks_document_id_chunk_index"
NEW_CHUNK_KEY = "uq_document_chunks_model_position"
LEGACY_MODEL = "intfloat/multilingual-e5-small"
LEGACY_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"


def upgrade() -> None:
    op.add_column("stores", sa.Column("embedding_profile", sa.Text(), server_default="e5-local", nullable=False))
    op.create_table(
        "product_embeddings",
        sa.Column("product_id", sa.Uuid(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("embedding_model_revision", sa.Text(), nullable=False),
        sa.Column("indexed_text", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(), nullable=False),
        sa.PrimaryKeyConstraint("product_id", "embedding_model", "embedding_model_revision"),
        sa.ForeignKeyConstraint(["product_id"], ["products.id"], ondelete="CASCADE"),
    )
    op.execute(sa.text("""
        INSERT INTO product_embeddings
            (product_id, embedding_model, embedding_model_revision, indexed_text, content_hash, embedding)
        SELECT id, embedding_model, embedding_model_revision, indexed_text, content_hash, embedding
        FROM products WHERE embedding IS NOT NULL
    """))
    op.drop_constraint(op.f("ck_products_embedding_provenance"), "products", type_="check")
    for column in PRODUCT_FIELDS:
        op.drop_column("products", column)

    op.alter_column("document_chunks", "embedding", existing_type=Vector(384), type_=Vector(), existing_nullable=False)
    op.drop_constraint(op.f(OLD_CHUNK_KEY), "document_chunks", type_="unique")
    op.create_unique_constraint(
        op.f(NEW_CHUNK_KEY), "document_chunks",
        ["document_id", "embedding_model", "embedding_model_revision", "chunk_index"],
    )


def downgrade() -> None:
    # The previous schema can only represent the original E5 index.
    for column in PRODUCT_FIELDS[:-1]:
        op.add_column("products", sa.Column(column, sa.Text()))
    op.add_column("products", sa.Column("embedding", Vector(384)))
    op.execute(sa.text(f"""
        UPDATE products AS p
        SET indexed_text = e.indexed_text, content_hash = e.content_hash,
            embedding_model = e.embedding_model, embedding_model_revision = e.embedding_model_revision,
            embedding = e.embedding
        FROM product_embeddings AS e
        WHERE p.id = e.product_id AND e.embedding_model = '{LEGACY_MODEL}'
            AND e.embedding_model_revision = '{LEGACY_REVISION}' AND vector_dims(e.embedding) = 384
    """))
    op.create_check_constraint(
        op.f("ck_products_embedding_provenance"), "products",
        "embedding IS NULL OR (indexed_text IS NOT NULL AND content_hash IS NOT NULL "
        "AND embedding_model IS NOT NULL AND embedding_model_revision IS NOT NULL)",
    )
    op.drop_table("product_embeddings")

    op.execute(sa.text(f"""
        DELETE FROM document_chunks
        WHERE embedding_model <> '{LEGACY_MODEL}' OR embedding_model_revision <> '{LEGACY_REVISION}'
            OR vector_dims(embedding) <> 384
    """))
    op.drop_constraint(op.f(NEW_CHUNK_KEY), "document_chunks", type_="unique")
    op.create_unique_constraint(op.f(OLD_CHUNK_KEY), "document_chunks", ["document_id", "chunk_index"])
    op.alter_column("document_chunks", "embedding", existing_type=Vector(), type_=Vector(384), existing_nullable=False)
    op.drop_column("stores", "embedding_profile")
