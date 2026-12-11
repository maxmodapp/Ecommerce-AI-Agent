import asyncio

import pytest
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy.exc import OperationalError

from backend.api import health
from backend.main import app, lifespan


@pytest.fixture(autouse=True)
def configure_test_database(monkeypatch):
    monkeypatch.setenv("CHAT_ENABLED", "false")
    monkeypatch.setenv("POSTGRES_DB", "agent_test")
    monkeypatch.setenv("POSTGRES_USER", "agent_test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "agent_test")


async def get_health() -> Response:
    async with lifespan(app), AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        return await client.get("/api/v1/health")


@pytest.mark.parametrize(
    ("has_extension", "expected_code", "expected_status"),
    [(True, 200, "ok"), (False, 503, "unavailable")],
)
def test_health_reports_pgvector_status(
    monkeypatch, has_extension, expected_code, expected_status
):
    monkeypatch.setattr(health, "has_vector_extension", lambda engine: has_extension)

    response = asyncio.run(get_health())

    assert response.status_code == expected_code
    assert response.json() == {"status": expected_status}


def test_health_handles_database_connection_failure(monkeypatch):
    def fail_to_connect(engine):
        raise OperationalError(None, None, RuntimeError("Detalle privado de conexión"))

    monkeypatch.setattr(health, "has_vector_extension", fail_to_connect)

    response = asyncio.run(get_health())

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}

