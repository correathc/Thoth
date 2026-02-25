"""Domain exception classes for Thoth."""


class ThothError(Exception):
    """Base exception for all Thoth domain errors."""

    status_code: int = 500


class ImageIngestError(ThothError):
    """Raised when image decoding or validation fails (HTTP 422)."""

    status_code: int = 422

    def __init__(self, message: str, code: str = "IMAGE_DECODE_ERROR") -> None:
        self.message = message
        self.code = code
        super().__init__(message)


class ImageTooLargeError(ThothError):
    """Raised when the uploaded image exceeds the maximum allowed size (HTTP 413)."""

    status_code: int = 413

    def __init__(self, max_bytes: int) -> None:
        max_mb = max_bytes // (1024 * 1024)
        self.message = f"Image exceeds maximum allowed size of {max_mb} MB"
        self.code = "IMAGE_TOO_LARGE"
        super().__init__(self.message)


class UnsupportedMimeTypeError(ThothError):
    """Raised when the MIME type is not in the allowed list (HTTP 422)."""

    status_code: int = 422

    def __init__(self, mime_type: str) -> None:
        self.message = f"Unsupported image format: {mime_type!r}"
        self.code = "UNSUPPORTED_MIME_TYPE"
        super().__init__(self.message)


class OptionsParseError(ThothError):
    """Raised when the options form field is not valid JSON (HTTP 422)."""

    status_code: int = 422

    def __init__(self, detail: str = "") -> None:
        self.message = "Options JSON is invalid"
        self.code = "OPTIONS_PARSE_ERROR"
        self.detail = detail
        super().__init__(self.message)


class ModelNotLoadedError(ThothError):
    """Raised when a required model has not been loaded yet (HTTP 503)."""

    status_code: int = 503

    def __init__(self, model_name: str) -> None:
        self.message = f"Model {model_name!r} not loaded"
        self.code = "MODELS_NOT_READY"
        super().__init__(self.message)


class AnalysisError(ThothError):
    """Raised when inference fails at any pipeline stage (HTTP 500)."""

    status_code: int = 500

    def __init__(self, stage: str, message: str) -> None:
        self.message = f"Analysis failed at stage {stage!r}: {message}"
        self.code = "INFERENCE_ERROR"
        super().__init__(self.message)
