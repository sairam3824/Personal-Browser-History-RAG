from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from bhrag.models import IngestRequest, QueryRequest, SetupRequest, StatusResponse, TimelineResponse
from bhrag.service import BrowserHistoryRAGService
from bhrag.storage import StorageError


def create_app(service: BrowserHistoryRAGService | None = None) -> FastAPI:
    rag_service = service or BrowserHistoryRAGService()

    app = FastAPI(title="Browser History RAG", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service() -> BrowserHistoryRAGService:
        return rag_service

    def require_passphrase(
        x_bhrag_passphrase: Annotated[str | None, Header(alias="X-BHRAG-Passphrase")] = None,
    ) -> str:
        if not x_bhrag_passphrase:
            raise HTTPException(status_code=401, detail="Missing X-BHRAG-Passphrase header.")
        return x_bhrag_passphrase

    @app.get("/health", response_model=StatusResponse)
    def health(
        service: BrowserHistoryRAGService = Depends(get_service),
        passphrase: str | None = Header(default=None, alias="X-BHRAG-Passphrase"),
    ) -> StatusResponse:
        return service.status(passphrase=passphrase)

    @app.post("/setup", response_model=StatusResponse)
    def setup(
        payload: SetupRequest,
        service: BrowserHistoryRAGService = Depends(get_service),
    ) -> StatusResponse:
        try:
            return service.setup(payload.passphrase)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest")
    def ingest(
        payload: IngestRequest,
        passphrase: str = Depends(require_passphrase),
        service: BrowserHistoryRAGService = Depends(get_service),
    ):
        try:
            return service.ingest(payload, passphrase=passphrase)
        except (StorageError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/query")
    def query(
        payload: QueryRequest,
        passphrase: str = Depends(require_passphrase),
        service: BrowserHistoryRAGService = Depends(get_service),
    ):
        try:
            return service.query(payload, passphrase=passphrase)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/timeline", response_model=TimelineResponse)
    def timeline(
        weeks: int = 12,
        anthropic_api_key: str | None = None,
        passphrase: str = Depends(require_passphrase),
        service: BrowserHistoryRAGService = Depends(get_service),
    ) -> TimelineResponse:
        try:
            return service.timeline(passphrase=passphrase, weeks=weeks, anthropic_api_key=anthropic_api_key)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/stats")
    def stats(
        passphrase: str = Depends(require_passphrase),
        service: BrowserHistoryRAGService = Depends(get_service),
    ):
        try:
            return service.stats_response(passphrase=passphrase)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/wipe")
    def wipe(
        passphrase: str = Depends(require_passphrase),
        service: BrowserHistoryRAGService = Depends(get_service),
    ):
        try:
            return service.wipe(passphrase=passphrase)
        except StorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
