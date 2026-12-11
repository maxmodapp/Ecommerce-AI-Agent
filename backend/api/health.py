from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.database.connection import has_vector_extension

router = APIRouter(prefix="/api/v1")


@router.get("/health", responses={503: {"description": "PostgreSQL no está listo"}})
def read_health(request: Request) -> JSONResponse:
    try:
        database_ready = has_vector_extension(request.app.state.database_engine)
    except SQLAlchemyError:
        database_ready = False

    if database_ready:
        return JSONResponse({"status": "ok"})

    return JSONResponse(
        {"status": "unavailable"},
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )

