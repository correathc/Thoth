# Thoth — API Contract

Base URL: `http://localhost:8000`
API version prefix: `/api/v1`

All responses are `application/json`. Errors follow the standard error envelope
defined in the Error Responses section.

---

## Pydantic Schemas

All schemas are defined with Pydantic v2. Copy these into `thoth/api/v1/schemas.py`.

```python
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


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
    confidence: float = Field(..., ge=0.0, le=1.0, description="OCR confidence (0–1)")
    bbox: BoundingBox = Field(..., description="Plate bounding box in original image pixels")


class VehicleResult(BaseModel):
    type: VehicleType = Field(..., description="Detected vehicle class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence (0–1)")
    bbox: BoundingBox = Field(..., description="Vehicle bounding box in original image pixels")


class ColorResult(BaseModel):
    name: VehicleColor = Field(..., description="Dominant color (Portuguese)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Color classifier confidence (0–1)")


class MakeModelResult(BaseModel):
    label: str = Field(..., description="Make and model, e.g. 'Chevrolet S10'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="CLIP cosine similarity score (0–1)")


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
        0.3, ge=0.0, le=1.0,
        description="Discard plate results below this threshold"
    )
    min_vehicle_confidence: float = Field(
        0.4, ge=0.0, le=1.0,
        description="Discard vehicle detections below this threshold"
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
```

---

## Endpoints

### POST /api/v1/analyze

Receive an image and return full vehicle recognition results.

#### Request

- **Method:** `POST`
- **Path:** `/api/v1/analyze`
- **Content-Type:** `multipart/form-data`

| Form Field | Type   | Required | Description                                                                                              |
| ---------- | ------ | -------- | -------------------------------------------------------------------------------------------------------- |
| `image`    | file   | Yes      | The vehicle image. Accepted MIME types: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`. Max 20 MB. |
| `options`  | string | No       | JSON string matching `AnalyzeOptions`. Omit to use defaults.                                             |

Example `options` value (as a JSON string in the form field):

```json
{
  "detect_plate": true,
  "detect_vehicle": true,
  "detect_color": true,
  "detect_make_model": false,
  "min_plate_confidence": 0.5,
  "min_vehicle_confidence": 0.4
}
```

#### cURL Example

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "image=@/path/to/car.jpg" \
  -F 'options={"detect_make_model": true}'
```

#### Response 200 — Success

```json
{
  "image_width": 1280,
  "image_height": 720,
  "plate": {
    "text": "ABC1D23",
    "format": "mercosul",
    "confidence": 0.94,
    "bbox": {
      "x1": 510,
      "y1": 580,
      "x2": 770,
      "y2": 640
    }
  },
  "vehicle": {
    "type": "car",
    "confidence": 0.88,
    "bbox": {
      "x1": 120,
      "y1": 100,
      "x2": 1160,
      "y2": 700
    }
  },
  "color": {
    "name": "prata",
    "confidence": 0.73
  },
  "make_model": {
    "label": "Fiat Argo",
    "confidence": 0.61
  },
  "processing_ms": 487
}
```

Fields that return `null`:

- `plate` is `null` when no plate was detected above `min_plate_confidence` or when
  `detect_plate` is `false`.
- `vehicle` is `null` when no vehicle was detected above `min_vehicle_confidence` or when
  `detect_vehicle` is `false`.
- `color` is `null` when `detect_color` is `false`.
- `make_model` is `null` when `detect_make_model` is `false`.

#### Response 422 — Validation Error

Returned when the image is unreadable, the MIME type is unsupported, or `options` JSON
is malformed.

```json
{
  "error": "Image could not be decoded",
  "code": "IMAGE_DECODE_ERROR",
  "details": null
}
```

```json
{
  "error": "Unsupported image format",
  "code": "UNSUPPORTED_MIME_TYPE",
  "details": [
    {
      "field": "image",
      "message": "Expected one of: image/jpeg, image/png, image/webp, image/bmp"
    }
  ]
}
```

```json
{
  "error": "Options JSON is invalid",
  "code": "OPTIONS_PARSE_ERROR",
  "details": [
    {
      "field": "options",
      "message": "JSON decode error at line 1"
    }
  ]
}
```

#### Response 413 — Image Too Large

```json
{
  "error": "Image exceeds maximum allowed size of 20 MB",
  "code": "IMAGE_TOO_LARGE",
  "details": null
}
```

#### Response 503 — Models Not Ready

Returned during startup before all models have been loaded.

```json
{
  "error": "One or more models are not yet loaded",
  "code": "MODELS_NOT_READY",
  "details": null
}
```

#### Response 500 — Internal Error

```json
{
  "error": "An unexpected error occurred during inference",
  "code": "INFERENCE_ERROR",
  "details": null
}
```

---

### GET /api/v1/health

Lightweight liveness/readiness probe.

- **Method:** `GET`
- **Path:** `/api/v1/health`
- **Auth:** None

Returns HTTP 200 with `status: "ok"` only when all models are loaded and the service
is ready to accept requests. Returns HTTP 503 during startup or if a model failed to load.

#### Response 200

```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

#### Response 503 — Service Unavailable

```json
{
  "status": "loading",
  "version": "0.1.0"
}
```

---

### GET /api/v1/models/status

Detailed status of each model. Useful for debugging deployment issues.

- **Method:** `GET`
- **Path:** `/api/v1/models/status`
- **Auth:** None

#### Response 200

```json
{
  "all_loaded": true,
  "models": [
    {
      "name": "fast-alpr (plate detector + OCR)",
      "status": "loaded",
      "size_mb": 118.4,
      "load_time_ms": 1240,
      "error": null
    },
    {
      "name": "yolov8n (vehicle detector)",
      "status": "loaded",
      "size_mb": 12.2,
      "load_time_ms": 380,
      "error": null
    },
    {
      "name": "clip-vit-b32 (make/model classifier)",
      "status": "loaded",
      "size_mb": 598.1,
      "load_time_ms": 3850,
      "error": null
    }
  ]
}
```

Possible `status` values per model:

| Value       | Meaning                                              |
| ----------- | ---------------------------------------------------- |
| `loaded`    | Model is in memory and ready                         |
| `loading`   | Model is being loaded (startup in progress)          |
| `error`     | Model failed to load — check `error` field for cause |
| `not_found` | Model file not found on disk                         |

---

## Standard Error Codes

| HTTP Status | Code                    | When                                                |
| ----------- | ----------------------- | --------------------------------------------------- |
| 413         | `IMAGE_TOO_LARGE`       | Image > 20 MB                                       |
| 422         | `IMAGE_DECODE_ERROR`    | Bytes cannot be decoded as an image                 |
| 422         | `UNSUPPORTED_MIME_TYPE` | MIME type not in allowed list                       |
| 422         | `OPTIONS_PARSE_ERROR`   | `options` field is not valid JSON                   |
| 422         | `OPTIONS_INVALID`       | `options` JSON does not match AnalyzeOptions schema |
| 500         | `INFERENCE_ERROR`       | Unhandled exception during model inference          |
| 503         | `MODELS_NOT_READY`      | Service is still loading models at startup          |

---

## Request Flow Notes

1. The `image` field is the only required field. All other form fields are optional.
2. The `options` field must be sent as a plain string containing valid JSON, not as a
   nested multipart file. This is the standard approach for sending structured metadata
   alongside a file in multipart/form-data.
3. The API does not persist images or results to disk. Every request is stateless.
4. The `processing_ms` value in the response measures server-side time from image decode
   start to JSON serialization. Network transfer time is not included.
5. Bounding box coordinates reference the image as received after the optional resize step.
   If the image was wider than 1920 px and was resized, coordinates are in the resized
   image space, not the original.
