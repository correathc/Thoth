"""Stage 1b — Vehicle detection via YOLOv8 (ultralytics)."""

import logging
from typing import Optional

import numpy as np

from thoth.api.v1.schemas import BoundingBox, VehicleResult, VehicleType
from thoth.core.models import LoadedModels

logger = logging.getLogger(__name__)

# COCO class IDs that represent vehicles relevant to the Brazilian fleet
_COCO_VEHICLE_MAP: dict[int, VehicleType] = {
    2: VehicleType.car,         # car
    3: VehicleType.motorcycle,  # motorcycle
    5: VehicleType.bus,         # bus
    7: VehicleType.truck,       # truck
}

# Minimum confidence threshold to consider a detection valid
_MIN_CONF = 0.3


def detect_vehicle(
    image: np.ndarray,
    models: LoadedModels,
    min_confidence: float = _MIN_CONF,
) -> Optional[VehicleResult]:
    """Detect the dominant vehicle in *image* using YOLOv8.

    Returns the single highest-confidence vehicle detection as a ``VehicleResult``,
    or ``None`` when:
    - the YOLO model is not loaded, or
    - no vehicle is detected above *min_confidence*.

    Bounding box coordinates are **pixel values** relative to *image*.
    """
    if models.yolo is None:
        logger.warning("[vehicle] YOLO model not loaded, skipping")
        return None

    try:
        from thoth.utils.image_utils import bgr_to_rgb

        rgb = bgr_to_rgb(image)
        results = models.yolo(rgb, verbose=False)

        if not results:
            return None

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None

        h, w = image.shape[:2]

        best_conf = 0.0
        best_bbox: Optional[BoundingBox] = None
        best_type = VehicleType.unknown

        for box in boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())

            if conf < min_confidence:
                continue

            vtype = _COCO_VEHICLE_MAP.get(cls_id, VehicleType.unknown)

            if conf > best_conf:
                best_conf = conf
                best_type = vtype
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2] in pixel coords
                best_bbox = BoundingBox(
                    x1=max(0, int(xyxy[0])),
                    y1=max(0, int(xyxy[1])),
                    x2=min(w, int(xyxy[2])),
                    y2=min(h, int(xyxy[3])),
                )

        if best_bbox is None:
            return None

        return VehicleResult(
            type=best_type,
            confidence=min(1.0, max(0.0, best_conf)),
            bbox=best_bbox,
        )

    except Exception as exc:
        logger.error("[vehicle] Detection error: %s", exc, exc_info=True)
        return None
