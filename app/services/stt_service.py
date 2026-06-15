# ──────────────────────────────────────────────────────────────
# app/services/stt_service.py — STT Orchestration Service
# Coordinates between HTTP handlers and the model registry.
#   • STTService.transcribe()
#       - Validates file size and content type.
#       - Retrieves the whisper model from the registry.
#       - Invokes model.transcribe().
#       - Returns the structured TranscriptionResult.
# ──────────────────────────────────────────────────────────────

"""STT orchestration service."""

from typing import Any

from app.core.config import Settings
from app.core.errors import PayloadTooLargeError, UnsupportedMediaError, ValidationAppError
from app.core.logger import get_logger
from app.models.loaders import WHISPER_MODEL_KEY
from app.models.registry import ModelRegistry
from app.models.stt_faster_whisper import TranscriptionResult

logger = get_logger(__name__)


class STTService:
    """Business logic orchestration for speech-to-text."""

    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self.registry = registry
        self.settings = settings

    def _validate_audio(self, file_bytes: bytes, content_type: str) -> None:
        """Ensure the uploaded audio is within limits and is a supported format."""

        if len(file_bytes) > self.settings.max_audio_upload_bytes:
            raise PayloadTooLargeError(
                "Audio file exceeds maximum allowed size.",
                {
                    "size_bytes": len(file_bytes),
                    "max_bytes": self.settings.max_audio_upload_bytes,
                },
            )

        if content_type not in self.settings.allowed_content_types:
            raise UnsupportedMediaError(
                "Unsupported audio media type.",
                {
                    "content_type": content_type,
                    "allowed": self.settings.allowed_content_types,
                },
            )

    def transcribe(
        self, file_bytes: bytes, content_type: str, language: str | None = None
    ) -> TranscriptionResult:
        """Validate input and run transcription via the whisper model."""

        self._validate_audio(file_bytes, content_type)

        if language:
            language = language.strip().lower()
            if not language.isalpha() or len(language) < 2:
                raise ValidationAppError("Invalid language code.", {"language": language})

        model = self.registry.get_model(WHISPER_MODEL_KEY)

        try:
            logger.info("stt_service_transcribe_start", bytes=len(file_bytes), content_type=content_type, language_hint=language)
            result = model.transcribe(file_bytes, language=language)
            logger.info("stt_service_transcribe_complete", language=result.language, segments=len(result.segments))
            return result
        except Exception as exc:
            logger.error("stt_service_transcribe_error", error=str(exc))
            raise
