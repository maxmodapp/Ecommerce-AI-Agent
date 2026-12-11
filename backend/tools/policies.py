from typing import Any

from langchain.tools import ToolRuntime, tool
from sqlalchemy.exc import SQLAlchemyError

from backend.database.search import FilterText
from backend.embeddings.base import EmbeddingError
from backend.rag.search import search_documents
from backend.tools import ToolContext


@tool
def search_policies(query: FilterText, runtime: ToolRuntime[Any]) -> dict[str, Any]:
    """Busca información de la tienda sobre cambios, devoluciones, envíos, pagos y FAQs."""
    context: ToolContext = runtime.context
    try:
        fragments = search_documents(
            context.engine, context.embedder, store_id=context.store_id, query=query
        )
    except (EmbeddingError, SQLAlchemyError):
        return {"status": "error", "fragments": []}

    return {
        "status": "ok",
        "fragments": [
            {
                "text": fragment.content,
                "title": fragment.title,
                "source_url": fragment.source_url,
            }
            for fragment in fragments
        ],
    }
