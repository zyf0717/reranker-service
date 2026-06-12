from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from reranker_service.config import Settings, get_settings
from reranker_service.errors import ModelLoadError, ModelNotLoadedError, RerankerError, ScoringError
from reranker_service.logging_config import configure_logging
from reranker_service.model import RerankerModel
from reranker_service.schemas import (
    HealthResponse,
    MetadataResponse,
    RerankRequest,
    RerankResponse,
)
from reranker_service.version import __version__


def create_app(settings: Settings | None = None, model: RerankerModel | None = None) -> FastAPI:
    settings = settings or get_settings()
    model = model or RerankerModel(settings)
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            model.load()
        except ModelLoadError:
            raise
        except Exception as exc:  # pragma: no cover - defensive startup boundary
            raise ModelLoadError(f"unexpected model load failure: {exc}") from exc
        yield

    app = FastAPI(
        title="BGE Reranker Service",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.model = model

    @app.exception_handler(RerankerError)
    async def reranker_error_handler(_request: Request, exc: RerankerError) -> JSONResponse:
        code = status.HTTP_500_INTERNAL_SERVER_ERROR
        if isinstance(exc, ModelNotLoadedError):
            code = status.HTTP_503_SERVICE_UNAVAILABLE
        elif isinstance(exc, ScoringError):
            code = status.HTTP_500_INTERNAL_SERVER_ERROR
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=settings.model_name,
            device=model.device,
            loaded=model.is_loaded(),
        )

    @app.get("/ready", response_model=HealthResponse)
    def ready() -> HealthResponse:
        if not model.is_loaded():
            raise HTTPException(status_code=503, detail="model is not loaded")
        return HealthResponse(
            status="ok",
            model=settings.model_name,
            device=model.device,
            loaded=True,
        )

    @app.get("/metadata", response_model=MetadataResponse)
    def metadata() -> MetadataResponse:
        resolved_device = model.device or settings.resolve_device()
        return MetadataResponse(
            model=settings.model_name,
            device=resolved_device,
            max_length=settings.max_length,
            max_documents=settings.max_documents,
            default_top_k=settings.default_top_k,
            use_fp16=(
                model.use_fp16
                if model.is_loaded()
                else settings.effective_use_fp16(resolved_device)
            ),
            version=__version__,
        )

    @app.post("/rerank", response_model=RerankResponse)
    def rerank(request: RerankRequest) -> RerankResponse:
        if len(request.documents) > settings.max_documents:
            raise HTTPException(
                status_code=413,
                detail=f"too many documents: maximum is {settings.max_documents}",
            )

        top_k = request.top_k or min(settings.default_top_k, len(request.documents))
        max_length = request.max_length or settings.max_length
        results = model.rerank(
            query=request.query,
            documents=request.documents,
            top_k=top_k,
            max_length=max_length,
            normalize=request.normalize,
            return_documents=request.return_documents,
        )
        return RerankResponse(
            model=settings.model_name,
            query=request.query,
            top_k=top_k,
            count=len(results),
            results=results,
        )

    return app


app = create_app()
