"""Pydantic v2 request/response schemas — matches docs/API.md exactly."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VehicleType(str, Enum):
    car = "car"
    motorcycle = "motorcycle"
    truck = "truck"
    bus = "bus"
    unknown = "unknown"


class VehicleColor(str, Enum):
    preto = "preto"
    branco = "branco"
    prata = "prata"
    cinza = "cinza"
    vermelho = "vermelho"
    azul = "azul"
    verde = "verde"
    amarelo = "amarelo"
    marrom = "marrom"
    bege = "bege"
    unknown = "unknown"


class PlateFormat(str, Enum):
    old = "old"          # ABC-1234
    mercosul = "mercosul"  # ABC1D23
    unknown = "unknown"


class ModelStatus(str, Enum):
    loaded = "loaded"
    loading = "loading"
    error = "error"
    not_found = "not_found"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Pixel coordinates. Origin is top-left corner of the image."""

    x1: int = Field(..., ge=0, description="Left edge")
    y1: int = Field(..., ge=0, description="Top edge")
    x2: int = Field(..., ge=0, description="Right edge")
    y2: int = Field(..., ge=0, description="Bottom edge")


class PlateResult(BaseModel):
    text: str = Field(..., description="OCR text of the license plate")
    format: PlateFormat = Field(..., description="Detected plate format")
    confidence: float = Field(..., ge=0.0, le=1.0, description="OCR confidence (0-1)")
    bbox: BoundingBox = Field(..., description="Plate bounding box in original image pixels")


class VehicleResult(BaseModel):
    type: VehicleType = Field(..., description="Detected vehicle class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence (0-1)")
    bbox: BoundingBox = Field(..., description="Vehicle bounding box in original image pixels")


class ColorResult(BaseModel):
    name: VehicleColor = Field(..., description="Dominant color (Portuguese)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Color classifier confidence (0-1)")


class MakeModelResult(BaseModel):
    label: str = Field(..., description="Make and model, e.g. 'Chevrolet S10'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="CLIP cosine similarity score (0-1)")


# ---------------------------------------------------------------------------
# Request options
# ---------------------------------------------------------------------------


class AnalyzeOptions(BaseModel):
    """Optional JSON blob sent alongside the image as the `options` form field."""

    detect_plate: bool = Field(True, description="Run plate detection")
    detect_vehicle: bool = Field(True, description="Run vehicle type detection")
    detect_color: bool = Field(True, description="Run color detection")
    detect_make_model: bool = Field(True, description="Run make/model classification")
    min_plate_confidence: float = Field(
        0.3,
        ge=0.0,
        le=1.0,
        description="Discard plate results below this threshold",
    )
    min_vehicle_confidence: float = Field(
        0.4,
        ge=0.0,
        le=1.0,
        description="Discard vehicle detections below this threshold",
    )


# ---------------------------------------------------------------------------
# Main response
# ---------------------------------------------------------------------------


class AnalysisResponse(BaseModel):
    """Full recognition result for a single image."""

    # Raw image metadata (after optional resize)
    image_width: int = Field(..., description="Width of the processed image in pixels")
    image_height: int = Field(..., description="Height of the processed image in pixels")

    # Per-component results (None when detection is disabled or nothing found)
    plate: Optional[PlateResult] = Field(None, description="Top plate detection result")
    vehicle: Optional[VehicleResult] = Field(None, description="Top vehicle detection result")
    color: Optional[ColorResult] = Field(None, description="Vehicle color")
    make_model: Optional[MakeModelResult] = Field(None, description="Make and model guess")

    # Timing (milliseconds, useful for benchmarking)
    processing_ms: int = Field(..., description="Total server-side processing time in ms")


# ---------------------------------------------------------------------------
# Health and status
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok' when the service is ready")
    version: str = Field(..., description="Application version string")


class SingleModelStatus(BaseModel):
    name: str
    status: ModelStatus
    size_mb: Optional[float] = None
    load_time_ms: Optional[int] = None
    error: Optional[str] = None


class ModelsStatusResponse(BaseModel):
    all_loaded: bool
    models: list[SingleModelStatus]


# ---------------------------------------------------------------------------
# Error envelope
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    field: Optional[str] = None
    message: str


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Human-readable error summary")
    code: str = Field(..., description="Machine-readable error code")
    details: Optional[list[ErrorDetail]] = None
