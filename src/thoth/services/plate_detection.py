"""Stage 1a — License plate detection and OCR via fast-alpr."""

import logging
from typing import Optional

import numpy as np

from thoth.api.v1.schemas import BoundingBox, PlateFormat, PlateResult
from thoth.core.models import LoadedModels
from thoth.utils.plate_format import (
    PlateFormat as PlateFmt,
    detect_format,
    format_plate,
)

logger = logging.getLogger(__name__)


def detect_plate(
    image: np.ndarray,
    models: LoadedModels,
    min_confidence: float = 0.3,
) -> Optional[PlateResult]:
    """Detect and read the license plate in *image* using fast-alpr.

    Returns the highest-confidence ``PlateResult`` found, or ``None`` when:
    - the ALPR model is not loaded, or
    - no plate is detected in the image, or
    - the best result is below *min_confidence*.

    The bounding box in the returned object is expressed in **pixel coordinates**
    of *image* as received (after any upstream resize).
    """
    if models.alpr is None:
        logger.warning("[plate] ALPR model not loaded, skipping")
        return None

    try:
        from thoth.utils.image_utils import bgr_to_rgb

        # fast-alpr operates on RGB arrays
        rgb = bgr_to_rgb(image)
        # fast-alpr >= 0.1.x uses .predict(), not .run()
        results = models.alpr.predict(rgb)

        if not results:
            return None

        def _ocr_conf(r: object) -> float:
            """Return a scalar confidence from an OCR result (handles list[float])."""
            ocr = getattr(r, "ocr", None)
            if ocr is None:
                return 0.0
            c = ocr.confidence
            if isinstance(c, list):
                return float(sum(c) / len(c)) if c else 0.0
            return float(c)

        # Select the result with the highest OCR confidence
        best = max(results, key=_ocr_conf)

        if best.ocr is None or not best.ocr.text:
            return None

        text = best.ocr.text.upper().strip()
        confidence = _ocr_conf(best)

        if confidence < min_confidence:
            return None

        # Map internal format enum to schema enum
        fmt = detect_format(text)
        if fmt == PlateFmt.MERCOSUL:
            plate_format = PlateFormat.mercosul
        elif fmt == PlateFmt.OLD:
            plate_format = PlateFormat.old
        else:
            plate_format = PlateFormat.unknown

        # Resolve bounding box to pixel coordinates
        h, w = image.shape[:2]
        raw_bbox = best.detection.bounding_box  # fast_alpr.base.BoundingBox (x1,y1,x2,y2 pixels)

        if hasattr(raw_bbox, "x1"):
            # fast-alpr BoundingBox dataclass: pixel coords
            x1_px = max(0, int(raw_bbox.x1))
            y1_px = max(0, int(raw_bbox.y1))
            x2_px = min(w, int(raw_bbox.x2))
            y2_px = min(h, int(raw_bbox.y2))
        elif hasattr(raw_bbox, "__iter__"):
            b = list(raw_bbox)
            # If any coordinate exceeds 1.0 the values are already in pixels
            if any(v > 1.0 for v in b):
                x1_px = max(0, int(b[0]))
                y1_px = max(0, int(b[1]))
                x2_px = min(w, int(b[2]))
                y2_px = min(h, int(b[3]))
            else:
                x1_px = max(0, int(b[0] * w))
                y1_px = max(0, int(b[1] * h))
                x2_px = min(w, int(b[2] * w))
                y2_px = min(h, int(b[3] * h))
        else:
            # Fallback: use full-frame bbox
            x1_px, y1_px, x2_px, y2_px = 0, 0, w, h

        bbox = BoundingBox(x1=x1_px, y1=y1_px, x2=x2_px, y2=y2_px)
        formatted = format_plate(text)

        return PlateResult(
            text=formatted,
            confidence=min(1.0, max(0.0, confidence)),
            format=plate_format,
            bbox=bbox,
        )

    except Exception as exc:
        logger.error("[plate] Detection error: %s", exc, exc_info=True)
        return None
