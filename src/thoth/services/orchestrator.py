"""
Main pipeline orchestrator.

Stage 1 (parallel): plate detection + vehicle detection
Stage 2 (parallel): color detection + make/model classification
Stage 3:            assemble AnalysisResponse
"""

import asyncio
import logging
import time
from typing import Optional

import numpy as np

from thoth.api.v1.schemas import (
    AnalysisResponse,
    AnalyzeOptions,
    ColorResult,
    MakeModelResult,
    PlateResult,
    VehicleResult,
)
from thoth.core.models import LoadedModels

logger = logging.getLogger(__name__)


async def analyze_image(
    image: np.ndarray,
    width: int,
    height: int,
    models: LoadedModels,
    options: AnalyzeOptions,
) -> AnalysisResponse:
    """
    Run the full recognition pipeline on a BGR ndarray.

    Returns an AnalysisResponse with all requested components populated.
    Components disabled via options will be None in the response.
    """
    start = time.perf_counter()
    loop = asyncio.get_event_loop()

    # ------------------------------------------------------------------
    # Stage 1: plate detection + vehicle detection (parallel)
    # ------------------------------------------------------------------
    plate_future: asyncio.Future[Optional[PlateResult]]
    vehicle_future: asyncio.Future[Optional[VehicleResult]]

    if options.detect_plate:
        from thoth.services.plate_detection import detect_plate

        plate_future = loop.run_in_executor(
            None, detect_plate, image, models, options.min_plate_confidence
        )
    else:
        plate_future = _resolved(None)

    if options.detect_vehicle:
        from thoth.services.vehicle_detection import detect_vehicle

        vehicle_future = loop.run_in_executor(
            None, detect_vehicle, image, models, options.min_vehicle_confidence
        )
    else:
        vehicle_future = _resolved(None)

    plate_result, vehicle_result = await asyncio.gather(plate_future, vehicle_future)

    # ------------------------------------------------------------------
    # Stage 2: color detection + make/model classification (parallel)
    # Both services use the vehicle bbox from Stage 1; if no vehicle was
    # detected they crop the full frame instead.
    # ------------------------------------------------------------------
    color_future: asyncio.Future[Optional[ColorResult]]
    make_model_future: asyncio.Future[Optional[MakeModelResult]]

    if options.detect_color:
        from thoth.services.color_detection import detect_color

        color_future = loop.run_in_executor(None, detect_color, image, vehicle_result, models)
    else:
        color_future = _resolved(None)

    if options.detect_make_model:
        from thoth.services.make_model import classify_make_model

        make_model_future = loop.run_in_executor(
            None, classify_make_model, image, vehicle_result, models
        )
    else:
        make_model_future = _resolved(None)

    color_result, make_model_result = await asyncio.gather(color_future, make_model_future)

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    logger.debug("Pipeline completed in %d ms", elapsed_ms)

    return AnalysisResponse(
        image_width=width,
        image_height=height,
        plate=plate_result,
        vehicle=vehicle_result,
        color=color_result,
        make_model=make_model_result,
        processing_ms=elapsed_ms,
    )


def _resolved(value: Optional[object]) -> "asyncio.Future[Optional[object]]":
    """Return an already-resolved future wrapping *value*."""
    loop = asyncio.get_event_loop()
    future: asyncio.Future[Optional[object]] = loop.create_future()
    future.set_result(value)
    return future  # type: ignore[return-value]
