"""Model loader singleton — all ML models loaded at startup via FastAPI lifespan."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelLoadStats:
    """Timing and error info captured during model loading."""

    load_time_ms: Optional[int] = None
    size_mb: Optional[float] = None
    error: Optional[str] = None


@dataclass
class LoadedModels:
    """Container for all loaded ML model instances."""

    alpr: Optional[Any] = None
    yolo: Optional[Any] = None
    clip_model: Optional[Any] = None
    clip_preprocess: Optional[Any] = None
    clip_catalog: Optional[dict[str, str]] = None

    # Per-model load stats (populated during startup)
    alpr_stats: ModelLoadStats = field(default_factory=ModelLoadStats)
    yolo_stats: ModelLoadStats = field(default_factory=ModelLoadStats)
    clip_stats: ModelLoadStats = field(default_factory=ModelLoadStats)

    @property
    def all_loaded(self) -> bool:
        return all(
            [
                self.alpr is not None,
                self.yolo is not None,
                self.clip_model is not None,
                self.clip_catalog is not None,
            ]
        )


_models = LoadedModels()


def get_models() -> LoadedModels:
    """Return the global model container (dependency-injectable)."""
    return _models


async def load_all_models(settings: Any) -> None:
    """Load all ML models at startup. Called from FastAPI lifespan."""
    loop = asyncio.get_event_loop()

    # Pre-import torch in the main thread to avoid circular-import errors
    # when multiple threads try to initialize torch.utils simultaneously.
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as exc:
        logger.warning("[models] torch pre-import failed: %s", exc)

    logger.info("[models] Loading all models in parallel thread pool...")
    await asyncio.gather(
        loop.run_in_executor(None, _load_alpr, settings),
        loop.run_in_executor(None, _load_yolo, settings),
        loop.run_in_executor(None, _load_clip, settings),
    )

    logger.info(
        "[models] Startup complete. all_loaded=%s alpr=%s yolo=%s clip=%s",
        _models.all_loaded,
        _models.alpr is not None,
        _models.yolo is not None,
        _models.clip_model is not None,
    )


def _load_alpr(settings: Any) -> None:
    """Load fast-alpr plate detector + OCR in current thread."""
    t0 = time.perf_counter()
    try:
        from fast_alpr import ALPR  # type: ignore[import]

        _models.alpr = ALPR(
            detector_model=settings.alpr_detection_model,
            ocr_model=settings.alpr_ocr_model,
        )
        elapsed = int((time.perf_counter() - t0) * 1000)
        _models.alpr_stats.load_time_ms = elapsed
        logger.info("[models] ALPR loaded in %d ms", elapsed)
    except Exception as exc:
        _models.alpr_stats.error = str(exc)
        logger.error("[models] Failed to load ALPR: %s", exc)


def _load_yolo(settings: Any) -> None:
    """Load YOLOv8 vehicle detector in current thread."""
    t0 = time.perf_counter()
    try:
        import torch
        from ultralytics import YOLO  # type: ignore[import]

        # PyTorch 2.6 changed the default of torch.load weights_only to True,
        # which breaks ultralytics 8.2.x model loading.  Patch torch.load to
        # preserve the pre-2.6 behaviour for this trusted model file.
        _orig_load = torch.load

        def _patched_load(f: Any, *args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return _orig_load(f, *args, **kwargs)

        torch.load = _patched_load  # type: ignore[assignment]
        try:
            model_path = settings.models_dir / settings.yolo_model
            _models.yolo = YOLO(str(model_path))
        finally:
            torch.load = _orig_load  # type: ignore[assignment]
        elapsed = int((time.perf_counter() - t0) * 1000)
        _models.yolo_stats.load_time_ms = elapsed

        # Approximate size on disk
        if model_path.exists():
            _models.yolo_stats.size_mb = round(model_path.stat().st_size / (1024 * 1024), 1)

        logger.info("[models] YOLO loaded in %d ms", elapsed)
    except Exception as exc:
        _models.yolo_stats.error = str(exc)
        logger.error("[models] Failed to load YOLO: %s", exc)


def _load_clip(settings: Any) -> None:
    """Load OpenCLIP ViT-B/32 and make/model catalog in current thread."""
    t0 = time.perf_counter()
    try:
        import json

        import open_clip  # type: ignore[import]

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval()
        _models.clip_model = model
        _models.clip_preprocess = preprocess

        catalog_path = settings.clip_catalog
        if catalog_path.exists():
            with open(catalog_path) as f:
                _models.clip_catalog = json.load(f)
            logger.info("[models] CLIP catalog loaded: %d entries", len(_models.clip_catalog))
        else:
            _models.clip_catalog = {}
            logger.warning("[models] CLIP catalog not found at %s — make/model disabled", catalog_path)

        elapsed = int((time.perf_counter() - t0) * 1000)
        _models.clip_stats.load_time_ms = elapsed
        logger.info("[models] CLIP loaded in %d ms", elapsed)
    except Exception as exc:
        _models.clip_stats.error = str(exc)
        logger.error("[models] Failed to load CLIP: %s", exc)
