"""Stage 2b — Vehicle make/model classification via OpenCLIP ViT-B/32."""

import logging
from typing import Optional

import numpy as np

from thoth.api.v1.schemas import MakeModelResult, VehicleResult
from thoth.core.models import LoadedModels

logger = logging.getLogger(__name__)


def classify_make_model(
    image: np.ndarray,
    vehicle: Optional[VehicleResult],
    models: LoadedModels,
) -> Optional[MakeModelResult]:
    """Classify vehicle make and model using OpenCLIP cosine similarity.

    Encodes the (optionally cropped) vehicle image into a 512-dim CLIP embedding,
    then computes cosine similarity against pre-built text embeddings for every
    entry in ``models.clip_catalog``.  Returns the top-1 match.

    Returns ``None`` when:
    - the CLIP model or catalog is not loaded, or
    - an unexpected error occurs during inference.
    """
    if models.clip_model is None or models.clip_catalog is None:
        logger.warning("[make_model] CLIP model not loaded, skipping")
        return None

    catalog: dict[str, str] = models.clip_catalog
    if not catalog:
        logger.warning("[make_model] CLIP catalog is empty, skipping")
        return None

    try:
        import torch
        import open_clip  # type: ignore[import]

        from thoth.utils.image_utils import crop_bbox, to_pil

        # Crop to vehicle region when bbox is available
        if vehicle is not None:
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

        # Preprocess image for CLIP
        pil_img = to_pil(roi)
        img_tensor = models.clip_preprocess(pil_img).unsqueeze(0)

        labels = list(catalog.keys())
        texts = list(catalog.values())

        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        text_tokens = tokenizer(texts)

        with torch.no_grad():
            image_features = models.clip_model.encode_image(img_tensor)
            text_features = models.clip_model.encode_text(text_tokens)

            # L2-normalize both feature vectors
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Cosine similarity → softmax to produce probability distribution
            similarity = (image_features @ text_features.T).squeeze(0)
            probs = similarity.softmax(dim=0)

            best_idx = int(probs.argmax().item())
            best_conf = float(probs[best_idx].item())

        label = labels[best_idx]  # e.g. "Toyota Corolla"

        return MakeModelResult(
            label=label,
            confidence=min(1.0, max(0.0, best_conf)),
        )

    except Exception as exc:
        logger.error("[make_model] Classification error: %s", exc, exc_info=True)
        return None
