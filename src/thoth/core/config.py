"""Application settings loaded from environment variables or .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Thoth"
    app_version: str = "0.1.0"
    debug: bool = False

    # Model paths
    models_dir: Path = Path("models")
    yolo_model: str = "yolov8n.pt"
    clip_catalog: Path = Path("src/thoth/models/clip_catalog.json")

    # Performance
    max_image_size: int = 1920
    min_image_size: int = 64
    jpeg_quality: int = 85

    # Max upload size (bytes) — 20 MB
    max_upload_bytes: int = 20 * 1024 * 1024

    # fast-alpr
    alpr_detection_model: str = "yolo-v9-t-384-license-plate-end2end"
    alpr_ocr_model: str = "global-plates-mobile-vit-v2-model"

    class Config:
        env_file = ".env"
        env_prefix = "THOTH_"


settings = Settings()
