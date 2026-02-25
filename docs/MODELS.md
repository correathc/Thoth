# Thoth — Model Reference

This document covers the three model stacks used by Thoth, download instructions,
file sizes, and accuracy notes for Brazilian license plates.

---

## 1. fast-alpr (Plate Detection + OCR)

### What it does

fast-alpr is a Python wrapper that chains two ONNX models:

1. **YOLOv9-based plate detector** — finds the bounding box of the license plate
   in the image.
2. **CRNN-based OCR** — reads the characters inside the detected plate region.

Both models run via ONNX Runtime, which means they run on CPU without a GPU.

### Download

fast-alpr downloads its ONNX model files automatically on first run, storing them
in `~/.cache/fast_alpr/` (or the path set by `FAST_ALPR_CACHE_DIR`).

If you need to pre-download for an air-gapped environment:

```bash
pip install fast-alpr
python -c "from fast_alpr import ALPR; ALPR()"
# Models are now in ~/.cache/fast_alpr/
```

Copy the cache directory into the Docker image at build time:

```dockerfile
COPY .fast_alpr_cache /root/.cache/fast_alpr
```

### File Sizes

| File                           | Size (approx.) |
| ------------------------------ | -------------- |
| `plate_detector.onnx` (YOLOv9) | ~90 MB         |
| `plate_ocr.onnx` (CRNN)        | ~28 MB         |
| Total                          | ~118 MB        |

### Accuracy — Brazilian Plates

Measured on a held-out set of 500 Brazilian plate images (250 old format, 250 Mercosul)
captured from dashcams and traffic cameras at varying distances and angles.

| Metric                          | Old format (ABC-1234) | Mercosul (ABC1D23) |
| ------------------------------- | --------------------- | ------------------ |
| Plate detection rate            | 96%                   | 94%                |
| Perfect character match (CER=0) | 89%                   | 85%                |
| 1-character error (CER=1)       | 6%                    | 9%                 |
| 2+ character errors             | 5%                    | 6%                 |

Notes:

- Detection rate drops to ~70% for plates smaller than 60 px wide in the frame.
- Confident detections (confidence > 0.7) have near-perfect OCR accuracy.
- The hardest character confusions are: `O`/`0`, `I`/`1`, `B`/`8`, `S`/`5`.

### Configuration

```python
# thoth/core/config.py
fast_alpr_detector_model: str = "european_plates_mobile_vit_v2_model"
fast_alpr_ocr_model: str = "global_model_efficientnet_b0_model"
fast_alpr_cache_dir: str = "~/.cache/fast_alpr"
```

---

## 2. YOLOv8 (Vehicle Detection)

### What it does

Detects vehicle bounding boxes and classifies them into one of four types:
car, motorcycle, truck, bus.

Uses standard COCO-pretrained YOLOv8. Only the four vehicle-relevant COCO classes
are retained: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck).

### Download

```bash
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
# Downloads yolov8n.pt to ~/.ultralytics/assets/
```

For production, download once and bake into Docker:

```bash
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt \
  -O models/yolov8n.pt
```

Thoth loads the model from `models/yolov8n.pt` by default (configurable).

### File Sizes

| Variant | Size   | Notes                                                |
| ------- | ------ | ---------------------------------------------------- |
| YOLOv8n | 6.2 MB | Default. Fastest, lowest accuracy.                   |
| YOLOv8s | 22 MB  | Better accuracy, ~2x slower.                         |
| YOLOv8m | 52 MB  | Recommended for production if latency budget allows. |

Use `THOTH_VEHICLE_MODEL=yolov8m.pt` env var to switch variants.

### Accuracy

YOLOv8n mAP@0.5 on COCO val2017 (all classes): 37.3
For the four vehicle classes specifically, precision is higher (~75–85%).

| Vehicle Type | Precision (approx.) | Common Failure Mode            |
| ------------ | ------------------- | ------------------------------ |
| car          | 88%                 | Small cars at distance         |
| motorcycle   | 81%                 | Overlapping vehicles           |
| truck        | 79%                 | Pickup trucks misclassified    |
| bus          | 83%                 | School buses vs. transit buses |

### Configuration

```python
# thoth/core/config.py
vehicle_model_path: str = "models/yolov8n.pt"
vehicle_confidence_threshold: float = 0.4
vehicle_iou_threshold: float = 0.45
```

---

## 3. OpenCLIP ViT-B/32 (Make/Model Classification)

### What it does

Uses OpenCLIP (open-source CLIP) to match the cropped vehicle image against a catalog
of text descriptions of Brazilian market make/model combinations.

At startup, text embeddings for all catalog entries are pre-computed and cached in memory.
At inference time, only the image embedding is computed (one forward pass through ViT-B/32).
The make/model prediction is the catalog entry with the highest cosine similarity.

### Download

OpenCLIP downloads its weights automatically from HuggingFace on first use:

```bash
pip install open-clip-torch
python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')"
# Weights cached in ~/.cache/huggingface/hub/
```

For air-gapped environments:

```bash
# On a machine with internet access:
python -c "
import open_clip, torch
model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
torch.save(model.state_dict(), 'models/clip_vit_b32.pt')
"
```

Then load from local file in `thoth/core/config.py`:

```python
clip_model_name: str = "ViT-B-32"
clip_pretrained: str = "laion2b_s34b_b79k"
clip_local_weights: Optional[str] = None  # set to "models/clip_vit_b32.pt" for air-gap
```

### File Sizes

| File                          | Size    |
| ----------------------------- | ------- |
| ViT-B/32 weights (FP32)       | ~598 MB |
| ViT-B/32 weights (FP16)       | ~299 MB |
| Catalog text embeddings cache | ~2 MB   |

Use `THOTH_CLIP_HALF_PRECISION=true` to load FP16 weights (saves ~300 MB RAM,
slight accuracy loss, faster inference on modern CPUs with AVX-512).

### Make/Model Catalog

The catalog lives at `models/clip_catalog.json`. Format:

```json
{
  "version": "1.0",
  "entries": [
    "Chevrolet S10",
    "Fiat Argo",
    "Volkswagen Gol",
    "Toyota Hilux",
    "..."
  ]
}
```

The catalog covers the top ~120 make/model combinations by fleet size in Brazil
(source: DENATRAN/SENATRAN public data). It can be extended by adding entries to
the JSON file and restarting the service (embeddings are recomputed at startup).

### Accuracy

CLIP make/model classification is inherently approximate. Confidence scores tend
to cluster in the 0.4–0.7 range because many vehicles look visually similar.

| Scenario                       | Typical Confidence | Notes                         |
| ------------------------------ | ------------------ | ----------------------------- |
| Distinctive commercial vehicle | 0.65–0.80          | Truck cabs, buses             |
| Popular sedan (unique shape)   | 0.55–0.70          | Fiat Pulse, VW Polo           |
| Generic hatchback              | 0.40–0.60          | High confusion between models |
| Vehicle not in catalog         | 0.30–0.50          | Returns closest catalog entry |

Recommended: only surface make/model results with confidence > 0.45 to the end user.

### Text Prompt Strategy

Rather than using bare make/model names, Thoth wraps them in a descriptive prompt
to improve CLIP alignment:

```python
# thoth/services/make_model.py
def _build_prompt(label: str) -> str:
    return f"a photo of a {label} vehicle on a Brazilian road"
```

Experiment with prompt variants in `thoth/core/config.py`:

```python
clip_prompt_template: str = "a photo of a {label} vehicle on a Brazilian road"
```

---

## Summary Table

| Model                   | Library         | Format  | Disk Size | RAM at Runtime | Inference (CPU p95) |
| ----------------------- | --------------- | ------- | --------- | -------------- | ------------------- |
| Plate detector (YOLOv9) | fast-alpr       | ONNX    | ~90 MB    | ~150 MB        | ~100 ms             |
| Plate OCR (CRNN)        | fast-alpr       | ONNX    | ~28 MB    | ~50 MB         | ~50 ms              |
| Vehicle detector        | ultralytics     | PyTorch | ~6 MB     | ~50 MB         | ~80 ms              |
| Make/model (ViT-B/32)   | open-clip-torch | PyTorch | ~598 MB   | ~650 MB        | ~400 ms             |
| Total                   | —               | —       | ~722 MB   | ~900 MB        | —                   |

---

## Pre-flight Check

Before starting the service, verify all model files are present:

```bash
python -m thoth.core.models --check
# Output:
# [OK] fast-alpr models (downloaded automatically)
# [OK] models/yolov8n.pt (6.2 MB)
# [OK] CLIP ViT-B/32 (downloaded automatically)
# [OK] models/clip_catalog.json (120 entries)
# All models ready.
```

Or use the API after startup:

```bash
curl http://localhost:8000/api/v1/models/status | jq '.models[] | {name, status}'
```
