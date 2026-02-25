"""Image utility helpers — crop, convert, resize."""

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from PIL import Image as PILImage


def crop_bbox(image: np.ndarray, bbox: list[float]) -> np.ndarray:
    """Crop image using a normalized bounding box [x1, y1, x2, y2].

    Values are expected in the range [0.0, 1.0] (relative to image dimensions).
    Returns the cropped region, or the full image when the bbox is degenerate.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    px1 = max(0, int(x1 * w))
    py1 = max(0, int(y1 * h))
    px2 = min(w, int(x2 * w))
    py2 = min(h, int(y2 * h))

    if px2 <= px1 or py2 <= py1:
        return image

    return image[py1:py2, px1:px2]


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (OpenCV) image array to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_pil(image: np.ndarray) -> "PILImage.Image":
    """Convert a BGR numpy array to a PIL Image (RGB mode)."""
    from PIL import Image

    return Image.fromarray(bgr_to_rgb(image))


def resize_keep_aspect(image: np.ndarray, max_side: int) -> np.ndarray:
    """Resize image so the longest side equals max_side, preserving aspect ratio.

    If both dimensions are already within max_side the image is returned unchanged.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image

    scale = max_side / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
