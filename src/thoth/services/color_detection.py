"""Stage 2a — Vehicle color detection using OpenCV HSV analysis."""

import logging
from typing import Optional

import cv2
import numpy as np

from thoth.api.v1.schemas import ColorResult, VehicleColor, VehicleResult
from thoth.core.models import LoadedModels

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HSV color range definitions
# ---------------------------------------------------------------------------
# Each entry: (schema_color_name, (H_min, S_min, V_min), (H_max, S_max, V_max))
# OpenCV HSV: H in [0, 179], S and V in [0, 255].
#
# Achromatic colors are distinguished by low saturation; hue is irrelevant for
# those classes so S_max is kept small.
# Red wraps around the hue wheel — handled with two ranges merged under "vermelho".

_COLOR_RANGES: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = [
    # --- Achromatic (order matters: checked before hue-based classes) ---
    ("branco",   (0,   0, 200), (180,  40, 255)),
    ("prata",    (0,   0, 150), (180,  45, 200)),
    ("cinza",    (0,   0,  80), (180,  45, 150)),
    ("preto",    (0,   0,   0), (180,  60,  80)),
    # --- Chromatic ---
    ("vermelho", (0,  100,  70), (10,  255, 255)),   # red low-hue
    ("vermelho", (165, 100,  70), (180, 255, 255)),  # red high-hue (wrap-around)
    ("azul",     (100, 100,  40), (130, 255, 255)),
    ("verde",    (40,  100,  40), (80,  255, 255)),
    ("amarelo",  (20,  100,  90), (35,  255, 255)),
    ("marrom",   (10,   60,  30), (22,  200, 160)),
    ("bege",     (15,   20,  150), (30,  80,  230)),
    ("orange_internal", (10, 130, 90), (20, 255, 255)),  # maps to marrom (closest)
]

# Internal names that have no direct VehicleColor entry are remapped here
_REMAP: dict[str, str] = {
    "orange_internal": "marrom",
}

# Minimum pixel coverage ratio to include a color in the ranking
_MIN_COVERAGE = 0.02


def _hsv_color_scores(hsv: np.ndarray) -> dict[str, int]:
    """Return a {color_name: pixel_count} dict for the given HSV image."""
    scores: dict[str, int] = {}
    for name, lo, hi in _COLOR_RANGES:
        mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        count = int(cv2.countNonZero(mask))
        canonical = _REMAP.get(name, name)
        scores[canonical] = scores.get(canonical, 0) + count
    return scores


def _to_vehicle_color(name: str) -> VehicleColor:
    """Map a color name string to the VehicleColor enum, defaulting to unknown."""
    try:
        return VehicleColor(name)
    except ValueError:
        return VehicleColor.unknown


def detect_color(
    image: np.ndarray,
    vehicle: Optional[VehicleResult],
    models: LoadedModels,  # noqa: ARG001 — kept for uniform service signature
) -> Optional[ColorResult]:
    """Detect the primary vehicle color using HSV histogram analysis.

    Crops to the vehicle bounding box when a ``VehicleResult`` is provided;
    otherwise operates on the full frame.

    Returns ``None`` only on unexpected errors — the service always produces a
    result when it can process the image.
    """
    try:
        # Crop to vehicle region when bbox is available
        if vehicle is not None:
            from thoth.utils.image_utils import crop_bbox

            # BoundingBox uses pixel ints; convert to normalized for crop_bbox helper
            h_img, w_img = image.shape[:2]
            norm_bbox = [
                vehicle.bbox.x1 / w_img,
                vehicle.bbox.y1 / h_img,
                vehicle.bbox.x2 / w_img,
                vehicle.bbox.y2 / h_img,
            ]
            roi = crop_bbox(image, norm_bbox)
        else:
            roi = image

        if roi.size == 0:
            roi = image

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        scores = _hsv_color_scores(hsv)

        if not scores:
            return ColorResult(name=VehicleColor.unknown, confidence=0.0)

        total_pixels = max(1, roi.shape[0] * roi.shape[1])

        # Filter out colors with negligible coverage before sorting
        filtered = {
            k: v for k, v in scores.items() if v / total_pixels >= _MIN_COVERAGE
        }
        if not filtered:
            # Fall back to top score even if below threshold
            filtered = scores

        sorted_colors = sorted(filtered.items(), key=lambda x: x[1], reverse=True)

        primary_name, primary_count = sorted_colors[0]
        primary_conf = min(1.0, primary_count / total_pixels)

        return ColorResult(
            name=_to_vehicle_color(primary_name),
            confidence=primary_conf,
        )

    except Exception as exc:
        logger.error("[color] Detection error: %s", exc, exc_info=True)
        return None
