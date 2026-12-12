# AI Ecommerce Agent Platform

**A multi-tenant, platform-agnostic AI assistant for ecommerce that connects shoppers with real products and store information through natural conversation.**

The assistant helps customers discover products, check current prices and stock, and get answers about store policies without navigating multiple pages or searching through an entire catalog.

Rather than building a separate chatbot for every store, this project provides a shared AI backend and an embeddable chat widget. A store adapter connects each ecommerce system to a common data model, allowing new integrations without redesigning the agent or the user interface.

The long-term vision is a self-service SaaS platform where merchants can connect their stores, synchronize their catalogs and policies, customize their assistants, and install the widget through guided onboarding. The architecture is designed to support multiple ecommerce platforms, with DulceMartina as the first live integration and Shopify and Tiendanube planned next.

**[Try the live assistant on DulceMartina](https://dulcemartina.com.ar/)** · [Features](#features) · [Architecture](#architecture) · [Run locally](#run-locally) · [Roadmap](#roadmap)

## Live integration

The assistant is deployed in **DulceMartina**, a real clothing ecommerce website that I also developed. It uses the store's published catalog, product images, and live variant availability rather than a mock product dataset.

Open the chat widget on [dulcemartina.com.ar](https://dulcemartina.com.ar/) and try a conversation in Spanish:

| Use case | Example |
| --- | --- |
| Product discovery | “¿Tenés algo cómodo para entrenar?” |
| Search with specific requirements | “¿Tenés pijamas en talle M?” |
| Contextual follow-up | “¿Del primero, qué talles están disponibles y cuánto cuesta?” |
| Customer support | “¿Cómo funcionan los cambios?” |

## Features

- **Conversational product discovery:** semantic search understands natural-language requests, with structured filters for category, brand, size, and color.
- **Live price and stock verification:** checks current availability through the store API instead of relying solely on indexed catalog data.
- **Grounded customer support:** retrieves relevant store policy excerpts to answer questions using store-specific information.
- **Interactive shopping experience:** displays product cards with images and links, streams responses, and understands follow-up references to previously shown products.
- **Persistent conversations:** returning guests can resume their chats when the browser retains the session.
- **Reusable store integrations:** a shared backend and widget, store-scoped data, configurable agent behavior, and adapter-based catalog and policy imports.
- **Flexible embedding providers:** supports hosted and local models, incremental indexing, and per-store embedding profiles.

The current assistant is read-only: it supports discovery, information retrieval, and availability checks, not order placement or cart modification.

## Architecture

The system separates agent orchestration, retrieval, data persistence, and ecommerce integrations. Store-specific API contracts are handled by adapters, while the core agent and widget operate on shared interfaces.

```mermaid
flowchart LR
    Widget["Storefront widget"] <-->|"Chat, history, SSE"| API["FastAPI"]
    API --> Agent["Gemini + LangChain / LangGraph"]
    API -->|"Sessions and messages"| DB[("PostgreSQL + pgvector")]
    Agent --> Tools["Read-only tools"]
    Tools --> Retrieval["RAG: semantic search + SQL"]
    Retrieval --> DB
    Retrieval --> Embeddings["Embedding provider"]
    Tools -->|"Live prices and stock"| Adapter["Store adapter"]
    Sync["Sync and indexing services"] --> Adapter
    Sync --> DB
    Sync --> Embeddings
    Adapter --> Store["Ecommerce API and policy content"]
```

### Agent and tool calling

Gemini receives the shopper's message, the store profile, and recent conversation context. The model can answer directly or select one or more tools through LangChain's agent loop. Tool results are returned to the model, which can make further calls before generating its final response, within an execution limit.

| Tool | Responsibility |
| --- | --- |
| `search_products` | Retrieve semantically relevant products while enforcing structured filters in SQL. |
| `get_product_details` | Retrieve an identified product, its images, and variants from PostgreSQL. |
| `get_product_availability` | Verify current prices and stock for a product or selected variants against the store API. |
| `search_policies` | Retrieve relevant indexed policy excerpts and their source metadata. |

[Agent implementation and prompt](backend/agents/basic.py)

### Retrieval-augmented generation (RAG)

The system uses two retrieval strategies, both backed by PostgreSQL and pgvector:

- **Product retrieval:** one embedding per product, model, and revision, generated from descriptive catalog fields. Cosine-distance ranking is combined with exact SQL filters on structured data. If size and color are requested together, the same variant must satisfy both conditions.
- **Policy retrieval:** store documents are split into chunks and retrieved by semantic relevance, with source metadata available to the agent.

Product discovery uses the indexed catalog snapshot. Volatile information such as prices and stock is verified on demand through the store adapter.

[Retrieval service](backend/rag/search.py) · [SQL queries](backend/database/search.py)

### Conversation and streaming

Conversation history is persisted in PostgreSQL. Ordered product IDs preserve references such as “the first one” across turns. The context sent to the model is bounded to five completed exchanges and 2,000 history tokens, using Gemini's token counter with a local estimate as fallback. The widget loads the latest 12 messages and supports history pagination.

FastAPI streams text through Server-Sent Events (SSE). Gemini writes a Markdown reply with markers for inline product cards and returns separate lists of mentioned products and relevant alternatives. The backend validates the IDs against tool results, inserts marked cards in place, and appends any unmarked mentions before the alternatives. The same endpoint also supports conventional JSON responses.

[Chat service](backend/services/chat.py) · [Chat API](backend/api/chat.py)

## Key engineering decisions

| Decision | Rationale and implementation |
| --- | --- |
| Adapter-based integration | Normalize external product and variant records into common schemas. Add new store integrations without duplicating the agent or widget. |
| Multi-tenant architecture | Scope catalog, policy, and conversation queries to each store; configure store-specific agent behavior and permitted storefront origins. |
| Snapshot-based synchronization | Validate imported catalogs, preserve internal IDs during upserts, and deactivate products removed from the source. Keep live availability checks separate from discovery. |
| Incremental indexing | Reuse unchanged product embeddings and policy chunks for the same model and revision. Build a replacement index before activating a new embedding profile, subject to a coverage check. |
| Session security and reliable turns | Store hashed session tokens, use secure HTTP-only cookies with an in-memory fallback, replay saved responses on retries using client message IDs, and serialize overlapping turns with a per-conversation lock. |

[Adapter contracts](backend/integrations/base.py) · [Catalog sync](backend/services/catalog_sync.py) · [Indexing](backend/services/indexing.py) · [Data model](backend/database/models.py) · [Session and message storage](backend/database/conversations.py)

## Technology stack

| Layer | Technologies |
| --- | --- |
| Backend | Python 3.12, FastAPI |
| AI orchestration | Google Gemini, LangChain, LangGraph |
| Embeddings | BGE-M3 via Cloudflare Workers AI; optional local multilingual E5 with Sentence Transformers and PyTorch |
| Database and retrieval | PostgreSQL, pgvector, SQLAlchemy, Alembic |
| Frontend | React, TypeScript, Vite |
| Testing | pytest |
| Deployment | Docker Compose for local development; Northflank and Neon for the live integration |

## Store integration

The integration workflow currently runs through the CLI:

1. Connect a store through an adapter implementing the shared integration contracts.
2. Import and normalize its catalog and policy content into PostgreSQL, then index it using the store's embedding profile.
3. Configure the store's agent behavior and allowed storefront origins.
4. Load `/widget/widget.js` on the storefront with its `data-store-id`. The loader embeds the React chat interface in an iframe.

DulceMartina is the first implemented adapter. Other ecommerce platforms require their own adapters; merchant self-service onboarding is planned, not yet implemented.

[Adapter contracts](backend/integrations/base.py) · [Widget loader](widget/src/loader.ts)

## Run locally

**Prerequisites:** Docker with Linux containers and Docker Compose. To enable real model calls using the hosted embedding profile, you also need a [Gemini API key](https://aistudio.google.com/apikey) and [Cloudflare Workers AI credentials](https://developers.cloudflare.com/workers-ai/get-started/rest-api/).

### 1. Start the services

Copy [`.env.example`](.env.example) to `.env` in the repository root and run:

```sh
docker compose up --build --wait
```

The API applies database migrations on startup. The default configuration also supports running tests with provider test doubles without external AI credentials.

[Health check](http://127.0.0.1:8000/api/v1/health) · [API documentation](http://127.0.0.1:8000/docs)

### 2. Enable the assistant and import a catalog

Set the following variables in `.env`, using a Gemini model ID available to your account:

```dotenv
CHAT_ENABLED=true
LOCAL_EMBEDDINGS_ENABLED=false
GEMINI_API_KEY=<your Gemini API key>
GEMINI_MODEL=<your Gemini model ID>
CLOUDFLARE_ACCOUNT_ID=<your Cloudflare account ID>
CLOUDFLARE_API_TOKEN=<your Workers AI token>
```

Rebuild the services and import DulceMartina's public catalog into a fresh local database:

```sh
docker compose up --build --wait
docker compose exec api python -m backend.integrations.dulcemartina \
  --store dulcemartina \
  --base-url https://dulcemartina.com.ar \
  --public-url https://dulcemartina.com.ar \
  --new-store-profile cloudflare-bge-m3
```

Open the [local chat widget](http://127.0.0.1:8000/embed/dulcemartina) or run a sample turn from the CLI, which prints tool calls and results alongside the final answer:

```sh
docker compose exec api python -m backend.agents.basic \
  --store dulcemartina "¿Tenés remeras de algodón?"
```

Rerun the integration command to refresh the catalog.

<a name="modelo-de-embeddings-por-tienda"></a>
<details>
<summary>Optional: local embeddings and policy retrieval</summary>

For local E5 embeddings, set `LOCAL_EMBEDDINGS_ENABLED=true` before building and use `--new-store-profile e5-local` when creating a store. The model downloads on first use; chat still uses Gemini. For an existing store, run `python -m backend.embeddings` inside the API container with the `reindex` and then `activate` subcommands, passing `--store` and `--profile` to each.

To test policy retrieval, add your own sample policy text to `backend/integrations/dulcemartina/politicas.md`. The adapter imports it as one document and the indexer splits it into chunks.

```sh
docker compose up --build --wait
docker compose exec api python -m backend.integrations.dulcemartina \
  --store dulcemartina --policies
```

</details>

### 3. Run the tests

```sh
docker compose exec api python -m pytest
docker compose exec api python -m pytest -m integration
```

The [test suite](backend/tests/) covers tool calling, streaming, retries, catalog synchronization, store scoping, and vector retrieval against PostgreSQL in integration tests.

Stop the local services with `docker compose down`; the database volume is preserved.

## Roadmap

The goal is to evolve the current integration into a reusable, self-service AI platform for ecommerce.

| Capability | Current status |
| --- | --- |
| Shopping assistant, policy retrieval, live availability, and streaming widget | Implemented |
| Multi-tenant backend, shared data model, and adapter architecture | Implemented |
| Live DulceMartina integration | Deployed |
| Store setup, catalog and policy synchronization | Implemented through the CLI; manual imports |
| Tiendanube and Shopify integrations | Planned |
| Event-driven catalog synchronization and periodic reconciliation | Planned |
| Authenticated order and cart workflows | Planned |
| Guided merchant onboarding and widget installation | Planned |

