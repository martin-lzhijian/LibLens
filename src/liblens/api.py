"""HTTP search API over one RetrievalService that was built before serving starts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Annotated, Self

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from liblens.artifacts import IntegrityError
from liblens.errors import UserFacingError
from liblens.search import (
    CATEGORIES,
    MAX_RRF_K,
    BM25Config,
    CanonicalCategory,
    HybridSearchResponse,
    IndexCounts,
    RRFConfig,
    SearchQuery,
    SearchResponse,
    SemanticSearchResponse,
)
from liblens.service import LibrarySummary, RetrievalService, SearchMode, SemanticStatus

MAX_QUERY_LENGTH = 500
MAX_TOP_K = 50
MAX_EVIDENCE_K = 10
WEB_DIR = Path(__file__).parent / "web"
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class SearchParams(BaseModel):
    """Query-string parameters; scoring parameters must belong to the selected mode."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)
    mode: SearchMode = "bm25"
    category: CanonicalCategory | None = None
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)
    evidence_k: int = Field(default=3, ge=1, le=MAX_EVIDENCE_K)
    k1: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    b: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    rrf_k: int | None = Field(default=None, ge=0, le=MAX_RRF_K)

    @model_validator(mode="after")
    def parameters_match_mode(self) -> Self:
        if not self.query.strip():
            raise ValueError("query must contain non-whitespace text")
        if self.mode == "semantic" and (self.k1 is not None or self.b is not None):
            raise ValueError("k1 and b apply only to bm25 and hybrid search")
        if self.mode != "hybrid" and self.rrf_k is not None:
            raise ValueError("rrf_k applies only to hybrid search")
        return self

    def search_query(self) -> SearchQuery:
        return SearchQuery(text=self.query, category=self.category,
                           top_k=self.top_k, evidence_k=self.evidence_k)

    def bm25(self) -> BM25Config | None:
        if self.mode == "semantic":
            return None
        values = {name: value for name, value in (("k1", self.k1), ("b", self.b))
                  if value is not None}
        return BM25Config(**values)

    def rrf(self) -> RRFConfig | None:
        return RRFConfig(k=self.rrf_k) if self.rrf_k is not None else None


class SearchResult(BaseModel):
    mode: SearchMode
    took_ms: float
    result: SearchResponse | SemanticSearchResponse | HybridSearchResponse


class Health(BaseModel):
    status: str = "ok"
    snapshot_ids: tuple[str, ...]
    counts: IndexCounts
    semantic: SemanticStatus


class CategorySummary(BaseModel):
    category: CanonicalCategory
    libraries: int


class ErrorBody(BaseModel):
    detail: str


def create_app(service: RetrievalService) -> FastAPI:
    app = FastAPI(
        title="LibraryLens", version="0.1.0",
        summary="Rank Python libraries for a task description, with documentation evidence.",
    )
    app.state.service = service

    @app.exception_handler(UserFacingError)
    async def unavailable(request: Request, error: UserFacingError) -> JSONResponse:
        # Locally composed, actionable setup failures (e.g. vectors not prepared).
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(IntegrityError)
    async def corrupt(request: Request, error: IntegrityError) -> JSONResponse:
        # Never echo internal paths or digests; the operator has the server log.
        return JSONResponse(status_code=500,
                            content={"detail": "Search artifacts failed integrity checks."})

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if not request.url.path.startswith(("/docs", "/redoc")):
            # The UI uses only same-origin scripts, styles, and API calls. Swagger UI
            # loads its own CDN assets, so its pages keep FastAPI's defaults.
            response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(snapshot_ids=service.snapshot_ids, counts=service.counts,
                      semantic=service.semantic_status())

    @app.get("/api/categories", response_model=list[CategorySummary])
    def categories() -> list[CategorySummary]:
        counts = Counter(item.category for item in service.libraries)
        return [CategorySummary(category=category, libraries=counts[category])
                for category in CATEGORIES]

    @app.get("/api/libraries", response_model=list[LibrarySummary])
    def libraries(category: CanonicalCategory | None = None) -> list[LibrarySummary]:
        return [item for item in service.libraries
                if category is None or item.category == category]

    @app.get("/api/search", response_model=SearchResult,
             responses={503: {"model": ErrorBody}, 500: {"model": ErrorBody}})
    def search(params: Annotated[SearchParams, Query()]) -> SearchResult:
        started = perf_counter()
        response = service.search(params.search_query(), mode=params.mode,
                                  bm25=params.bm25(), rrf=params.rrf())
        return SearchResult(mode=params.mode, took_ms=(perf_counter() - started) * 1000,
                            result=response)

    return app
