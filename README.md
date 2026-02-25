# Thoth 🚗

**Offline vehicle recognition API** — license plate (LPR), make/model, color and vehicle type detection.

## Stack

- **Plate recognition**: fast-alpr (YOLOv9 + CRNN)
- **Vehicle detection**: YOLOv8 (ultralytics)
- **Color detection**: OpenCV HSV
- **Make/Model**: OpenCLIP (ViT-B/32)
- **API**: FastAPI + uvicorn

## Quick start

```bash
docker compose up
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "image=@car.jpg"
```
