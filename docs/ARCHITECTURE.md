# Thoth — Architecture

## System Overview

Thoth is a fully offline REST API that receives a vehicle image and returns structured
recognition data: license plate text, vehicle type, color, and make/model.
All inference runs locally using ONNX and PyTorch models — no external API calls.

```
                         ┌─────────────────────────────────────────────┐
                         │              Thoth API (FastAPI)             │
                         │                port 8000                     │
                         └─────────────────────┬───────────────────────┘
                                               │
                         POST /api/v1/analyze  │  multipart/form-data
                         ──────────────────────┘
                                               │
                                               ▼
                         ┌─────────────────────────────────────────────┐
                         │           ImageIngestionService              │
                         │  • Validate MIME type (JPEG/PNG/WEBP/BMP)   │
                         │  • Decode bytes → OpenCV BGR ndarray         │
                         │  • Resize if width > 1920 px (keep AR)      │
                         └─────────────────────┬───────────────────────┘
                                               │  cv2.Mat
                                               │
                          ┌────────────────────┼────────────────────┐
                          │                    │                    │
                          ▼                    ▼                    ▼
          ┌───────────────────┐  ┌───────────────────┐  ┌──────────────────────┐
          │  PlateDetection   │  │ VehicleDetection  │  │  (orchestrator wait) │
          │  Service          │  │ Service           │  │                      │
          │                   │  │                   │  │                      │
          │  fast-alpr        │  │  YOLOv8 ultraly-  │  │  Runs after vehicle  │
          │  (YOLOv9 detect   │  │  tics             │  │  bbox is known       │
          │   + CRNN OCR)     │  │                   │  └──────────────────────┘
          │                   │  │  Classes:         │
          │  Outputs:         │  │  car, motorcycle  │
          │  • plate text     │  │  truck, bus       │
          │  • bbox           │  │                   │
          │  • confidence     │  │  Outputs:         │
          └────────┬──────────┘  │  • vehicle bbox   │
                   │             │  • vehicle type   │
                   │             │  • confidence     │
                   │             └────────┬──────────┘
                   │                      │
                   │                      │  vehicle bbox (x1,y1,x2,y2)
                   │                      │
                   │             ┌────────┴────────────────────────────┐
                   │             │                                     │
                   │             ▼                                     ▼
                   │  ┌──────────────────────┐            ┌───────────────────────┐
                   │  │  ColorDetection      │            │  MakeModelClassifi-   │
                   │  │  Service             │            │  cation Service       │
                   │  │                      │            │                       │
                   │  │  OpenCV HSV          │            │  OpenCLIP ViT-B/32    │
                   │  │  • Crop vehicle bbox │            │  • Crop vehicle bbox  │
                   │  │  • Convert BGR→HSV   │            │  • CLIP image embed   │
                   │  │  • Mask + histogram  │            │  • Cosine sim vs      │
                   │  │  • Top-1 color from  │            │    text prompts for   │
                   │  │    10 color classes  │            │    make/model catalog │
                   │  │                      │            │                       │
                   │  │  Outputs:            │            │  Outputs:             │
                   │  │  • color name (pt-BR)│            │  • make/model label   │
                   │  │  • confidence        │            │  • confidence         │
                   │  └──────────┬───────────┘            └───────────┬───────────┘
                   │             │                                     │
                   └─────────────┴─────────────────────────┬──────────┘
                                                           │
                                                           ▼
                                         ┌─────────────────────────────────┐
                                         │       ResponseAssembler          │
                                         │  • Merge all service outputs     │
                                         │  • Build AnalysisResponse        │
                                         │  • Validate with Pydantic v2     │
                                         └─────────────────────────────────┘
                                                           │
                                                           ▼
                                                   JSON response
```

---

## Processing Pipeline

### Stage 0 — Image Ingestion

Input: raw bytes from multipart upload.

1. Validate Content-Type is one of: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`.
2. Decode via `cv2.imdecode` into BGR ndarray.
3. If width > 1920 px, resize proportionally to 1920 px wide.
4. Fail fast on corrupt or unsupported images with HTTP 422.

### Stage 1 — Parallel Detection (Plate + Vehicle)

Both services run on the same image simultaneously (Python asyncio + threadpool executor).

#### PlateDetectionService

- Library: `fast-alpr` (wraps YOLOv9 for plate bounding-box detection and CRNN for OCR).
- Input: BGR ndarray.
- Output: list of plate candidates sorted by detection confidence descending.
- Returns top-1 candidate only (highest confidence).
- Brazilian plate format validation applied post-OCR with regex:
  - Old format: `[A-Z]{3}-?\d{4}` (e.g., ABC-1234)
  - Mercosul format: `[A-Z]{3}\d[A-Z]\d{2}` (e.g., ABC1D23)
- If OCR text does not match either pattern, `plate.text` is returned as-is but
  `plate.format` is set to `"unknown"`.

#### VehicleDetectionService

- Library: `ultralytics` YOLOv8 (`yolov8n.pt` by default, configurable).
- Classes filtered to COCO IDs: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck).
- Returns highest-confidence detection bbox and maps COCO class to internal type enum.
- If no vehicle detected, subsequent color and make/model services receive full-frame bbox.

### Stage 2 — Sequential Services (require vehicle bbox)

Both run after Stage 1 completes. They can themselves run in parallel since they only
need the vehicle crop.

#### ColorDetectionService

- Crop vehicle region from BGR image using bbox from Stage 1.
- Convert BGR crop to HSV with `cv2.cvtColor`.
- Apply saturation mask (S > 40) to exclude near-grayscale pixels.
- Compute H histogram (180 bins).
- Map dominant hue range to one of 10 color classes:
  - preto, branco, prata, cinza, vermelho, azul, verde, amarelo, marrom, bege
- Achromatic detection (low saturation across frame) used to distinguish
  preto/branco/prata/cinza before hue analysis.

#### MakeModelClassificationService

- Library: `open-clip-torch` (ViT-B/32, pretrained on `laion2b_s34b_b79k`).
- Crop vehicle region from BGR image.
- Convert BGR crop to RGB PIL Image, apply CLIP preprocessing.
- Encode image to 512-dim embedding.
- Compare against pre-computed text embeddings for make/model catalog
  (Brazilian market: ~120 entries, e.g., "Chevrolet S10", "Fiat Argo").
- Return top-1 by cosine similarity with confidence score (0.0–1.0).
- Catalog stored as `models/clip_catalog.json` — text embeddings computed at startup
  and cached in memory.

### Stage 3 — Assembly

ResponseAssembler merges outputs from all services into a single Pydantic model
and serializes to JSON.

---

## Module Responsibilities

```
thoth/
├── main.py                      # FastAPI app factory, lifespan, router mounting
├── api/
│   └── v1/
│       ├── routes.py            # Route definitions (/analyze, /health, /models/status)
│       └── schemas.py           # All Pydantic v2 request/response models
├── services/
│   ├── image_ingestion.py       # Stage 0: decode + validate + resize
│   ├── plate_detection.py       # Stage 1a: fast-alpr wrapper
│   ├── vehicle_detection.py     # Stage 1b: YOLOv8 wrapper
│   ├── color_detection.py       # Stage 2a: HSV color classifier
│   └── make_model.py            # Stage 2b: CLIP make/model classifier
├── core/
│   ├── config.py                # Settings via Pydantic BaseSettings / env vars
│   ├── models.py                # Model loader (singletons, loaded at startup)
│   └── exceptions.py            # Domain exception classes
├── utils/
│   ├── plate_format.py          # Brazilian plate regex validation
│   └── image_utils.py           # Resize, crop, format conversion helpers
├── models/
│   ├── clip_catalog.json        # Make/model text catalog + cached embeddings
│   └── README.md                # Download instructions for ONNX/PT model files
├── tests/
│   ├── conftest.py              # Pytest fixtures (test client, sample images)
│   ├── test_api.py              # Integration tests for HTTP endpoints
│   ├── test_plate.py            # Unit tests for PlateDetectionService
│   ├── test_vehicle.py          # Unit tests for VehicleDetectionService
│   ├── test_color.py            # Unit tests for ColorDetectionService
│   └── test_make_model.py       # Unit tests for MakeModelClassificationService
├── Dockerfile
└── docker-compose.yml
```

---

## Performance Targets

| Module            | Target Latency (p95) | Notes                                 |
| ----------------- | -------------------- | ------------------------------------- |
| Image ingestion   | < 10 ms              | Decode + resize in-memory             |
| Plate detection   | < 150 ms             | YOLOv9 ONNX on CPU                    |
| Vehicle detection | < 80 ms              | YOLOv8n ONNX on CPU                   |
| Color detection   | < 5 ms               | Pure OpenCV, no neural network        |
| Make/model (CLIP) | < 400 ms             | ViT-B/32 inference on CPU             |
| Total end-to-end  | < 600 ms             | Stages 1a+1b parallel, 2a+2b parallel |

All targets assume CPU-only inference on a modern x86-64 machine (4+ cores, 8 GB RAM).
GPU acceleration (CUDA) will improve CLIP latency significantly.

---

## Concurrency Model

- FastAPI runs with `uvicorn` (async event loop).
- CPU-bound inference is delegated to a `ThreadPoolExecutor` via `asyncio.run_in_executor`.
- Stage 1 (plate + vehicle) dispatches two threads concurrently.
- Stage 2 (color + make/model) dispatches two threads concurrently after Stage 1.
- Recommended: `--workers 1` with thread pool size = number of CPU cores.
  Multiple uvicorn workers would each load their own model copies, consuming more RAM.

---

## Limitations and Known Issues

### Accuracy

- **Plate detection** accuracy degrades significantly for:
  - Images with severe motion blur or extreme angles (> 30 degrees yaw).
  - Plates that are partially occluded or dirty.
  - Very small plates (plate width < 60 px in the input image).
- **Make/model classification** via CLIP is approximate:
  - Confidence rarely exceeds 0.65 for visually similar models.
  - Only models in the catalog can be returned — unknown makes return the closest match.
  - Catalog covers the Brazilian market (DENATRAN top-300 makes/models by fleet size).
- **Color detection** has known confusion between:
  - Prata and cinza (both low-saturation, HSV-based distinction is heuristic).
  - Marrom and bege under warm artificial lighting.
- **Vehicle type** classification relies on COCO classes — trucks with non-standard
  bodies (e.g., pickup trucks configured as car) may be misclassified.

### Operational

- All models are loaded at startup and held in memory. Total memory footprint:
  - fast-alpr ONNX: ~120 MB
  - YOLOv8n: ~12 MB
  - CLIP ViT-B/32: ~600 MB
  - Total peak RSS: ~900 MB
- Model files must be present before startup. The API will refuse to start if any
  model file is missing (checked in lifespan).
- The API is stateless — no database, no disk writes at runtime.
- There is no authentication on the API. Deploy behind a reverse proxy or API gateway
  if exposing to untrusted networks.
- Rate limiting is not built in. Use nginx or a proxy layer for throttling.
- Maximum input image size is 20 MB (enforced at the multipart parser level).
  Images larger than 1920 px wide are resized automatically.

### Not Supported

- Video stream processing (send individual frames).
- Batch processing in a single request (send one image per request).
- Non-Brazilian plate formats (the OCR still runs, but format validation will
  return `format: "unknown"`).
- Real-time model hot-reload (restart the container to update models).
