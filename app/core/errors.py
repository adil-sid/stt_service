# ──────────────────────────────────────────────────────────────
# app/core/errors.py — Custom Exception Hierarchy
# Defines a structured exception hierarchy for the service:
#   • AppError (base)       — generic application-level error
#   • ValidationAppError    — 422 validation failures
#   • ModelLoadError        — 503 when a model fails to load
#   • InferenceError        — 500 when transcription fails
#   • UnsupportedMediaError — 415 when audio format is invalid
#   • PayloadTooLargeError  — 413 when file exceeds size limit
#   • ErrorEnvelope         — helper to build standardised JSON
#     error responses with code, message, and detail fields.
# All exceptions carry an HTTP status code so global handlers
# in main.py can return the correct response automatically.
# ──────────────────────────────────────────────────────────────

"""Application error types and HTTP exception mapping."""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ErrorEnvelope:
    """Standard error response payload."""

    code: str
    message: str
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the envelope into the API error shape."""

        payload: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": self.message,
            }
        }
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class AppError(Exception):
    """Base service exception that can be rendered as an API error."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ValidationAppError(AppError):
    """Raised when request data is semantically invalid."""

    status_code = 422
    code = "validation_error"


class ModelLoadError(AppError):
    """Raised when an STT model cannot be loaded."""

    status_code = 503
    code = "model_load_error"


class InferenceError(AppError):
    """Raised when model inference (transcription) fails."""

    status_code = 500
    code = "inference_error"


class UnsupportedMediaError(AppError):
    """Raised when the uploaded audio format is not supported."""

    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLargeError(AppError):
    """Raised when the uploaded file exceeds the size limit."""

    status_code = 413
    code = "payload_too_large"
