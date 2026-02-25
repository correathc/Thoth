"""
API v1 routes.

Endpoints:
  POST /api/v1/analyze        — full vehicle recognition
  GET  /api/v1/health         — liveness/readiness probe
  GET  /api/v1/models/status  — per-model load status
"""

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from thoth.api.v1.schemas import (
    AnalysisResponse,
    AnalyzeOptions,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelStatus,
    ModelsStatusResponse,
    SingleModelStatus,
)
from thoth.core.config import settings
from thoth.core.exceptions import (
    AnalysisError,
    ImageIngestError,
    ImageTooLargeError,
    ModelNotLoadedError,
    OptionsParseError,
    UnsupportedMimeTypeError,
)
from thoth.core.models import get_models
from thoth.services.image_ingestion import ingest_image
from thoth.services.orchestrator import analyze_image

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# POST /analyze
# ---------------------------------------------------------------------------


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def analyze(
    image: UploadFile = File(..., description="Vehicle image (JPEG/PNG/WebP/BMP)"),
    options: Optional[str] = Form(None, description="JSON string matching AnalyzeOptions"),
) -> AnalysisResponse:
    """Analyze a vehicle image — detect plate, vehicle type, color, and make/model."""

    models = get_models()

    # Parse options -------------------------------------------------------
    opts = AnalyzeOptions()
    if options is not None:
        try:
            opts = AnalyzeOptions.model_validate_json(options)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=ErrorResponse(
                    error="Options JSON is invalid",
                    code="OPTIONS_PARSE_ERROR",
                    details=[ErrorDetail(field="options", message=str(exc))],
                ).model_dump(),
            ) from exc

    # Read image bytes with size check ------------------------------------
    data = await image.read()
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=ErrorResponse(
                error=f"Image exceeds maximum allowed size of {settings.max_upload_bytes // (1024 * 1024)} MB",
                code="IMAGE_TOO_LARGE",
            ).model_dump(),
        )

    # Ingest (decode + validate + resize) ---------------------------------
    content_type = image.content_type or ""
    try:
        ingested = await ingest_image(
            data,
            content_type=content_type,
            max_size=settings.max_image_size,
            min_size=settings.min_image_size,
        )
    except UnsupportedMimeTypeError as exc:
        raise HTTPException(
            status_code=422,
            detail=ErrorResponse(
                error="Unsupported image format",
                code="UNSUPPORTED_MIME_TYPE",
                details=[
                    ErrorDetail(
                        field="image",
                        message="Expected one of: image/jpeg, image/png, image/webp, image/bmp",
                    )
                ],
            ).model_dump(),
        ) from exc
    except ImageTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail=ErrorResponse(error=exc.message, code=exc.code).model_dump(),
        ) from exc
    except ImageIngestError as exc:
        raise HTTPException(
            status_code=422,
            detail=ErrorResponse(error=exc.message, code=exc.code).model_dump(),
        ) from exc

    # Run pipeline --------------------------------------------------------
    try:
        result = await analyze_image(
            image=ingested.array,
            width=ingested.width,
            height=ingested.height,
            models=models,
            options=opts,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=503,
            detail=ErrorResponse(
                error="One or more models are not yet loaded",
                code="MODELS_NOT_READY",
            ).model_dump(),
        ) from exc
    except AnalysisError as exc:
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                error="An unexpected error occurred during inference",
                code="INFERENCE_ERROR",
            ).model_dump(),
        ) from exc

    return result


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
async def health() -> JSONResponse:
    """Liveness/readiness probe. Returns 200 only when all models are loaded."""
    models = get_models()
    body = HealthResponse(status="ok" if models.all_loaded else "loading", version=settings.app_version)
    status_code = 200 if models.all_loaded else 503
    return JSONResponse(content=body.model_dump(), status_code=status_code)


# ---------------------------------------------------------------------------
# GET /models/status
# ---------------------------------------------------------------------------


@router.get("/models/status", response_model=ModelsStatusResponse)
async def models_status() -> ModelsStatusResponse:
    """Detailed load status for each ML model. Useful for debugging deployments."""
    models = get_models()

    def _status(loaded: bool, error: Optional[str]) -> ModelStatus:
        if error:
            return ModelStatus.error
        return ModelStatus.loaded if loaded else ModelStatus.loading

    return ModelsStatusResponse(
        all_loaded=models.all_loaded,
        models=[
            SingleModelStatus(
                name="fast-alpr (plate detector + OCR)",
                status=_status(models.alpr is not None, models.alpr_stats.error),
                size_mb=models.alpr_stats.size_mb,
                load_time_ms=models.alpr_stats.load_time_ms,
                error=models.alpr_stats.error,
            ),
            SingleModelStatus(
                name="yolov8n (vehicle detector)",
                status=_status(models.yolo is not None, models.yolo_stats.error),
                size_mb=models.yolo_stats.size_mb,
                load_time_ms=models.yolo_stats.load_time_ms,
                error=models.yolo_stats.error,
            ),
            SingleModelStatus(
                name="clip-vit-b32 (make/model classifier)",
                status=_status(models.clip_model is not None, models.clip_stats.error),
                size_mb=models.clip_stats.size_mb,
                load_time_ms=models.clip_stats.load_time_ms,
                error=models.clip_stats.error,
            ),
        ],
    )
