"""Stage 0 — Image ingestion: decode, validate MIME type, resize."""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# MIME types accepted at the route level (fast-path rejection)
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@dataclass
class IngestedImage:
    """Decoded and optionally resized image ready for pipeline stages."""

    array: np.ndarray  # HWC BGR (OpenCV format)
    width: int
    height: int
    original_width: int
    original_height: int


async def ingest_image(
    data: bytes,
    content_type: str = "",
    max_size: int = 1920,
    min_size: int = 64,
) -> IngestedImage:
    """
    Decode, validate and optionally resize the uploaded image bytes.

    Args:
        data: Raw bytes from the multipart upload.
        content_type: MIME type reported by the client (used for early rejection).
        max_size: Longest side max pixels; image will be downscaled to fit.
        min_size: Minimum width AND height in pixels.

    Returns:
        IngestedImage with a BGR ndarray ready for OpenCV / YOLO / CLIP.

    Raises:
        ImageIngestError: If bytes are empty, MIME type unsupported, or decoding fails.
        ImageTooLargeError: If payload exceeds configured limit (checked upstream).
    """
    import cv2

    from thoth.core.exceptions import ImageIngestError, UnsupportedMimeTypeError

    # MIME type check (skip when content_type is empty — e.g. tests)
    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise UnsupportedMimeTypeError(content_type)

    if not data:
        raise ImageIngestError("Empty image data", code="IMAGE_DECODE_ERROR")

    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise ImageIngestError(f"Failed to decode image: {exc}", code="IMAGE_DECODE_ERROR") from exc

    if img is None:
        raise ImageIngestError(
            "Image could not be decoded — unsupported format or corrupted data",
            code="IMAGE_DECODE_ERROR",
        )

    orig_h, orig_w = img.shape[:2]

    if orig_w < min_size or orig_h < min_size:
        raise ImageIngestError(
            f"Image too small: {orig_w}x{orig_h}, minimum {min_size}x{min_size}",
            code="IMAGE_DECODE_ERROR",
        )

    h, w = orig_h, orig_w

    # Resize if the longest side exceeds max_size (maintain aspect ratio)
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug("Resized %dx%d -> %dx%d", w, h, new_w, new_h)
        w, h = new_w, new_h

    return IngestedImage(
        array=img,
        width=w,
        height=h,
        original_width=orig_w,
        original_height=orig_h,
    )
