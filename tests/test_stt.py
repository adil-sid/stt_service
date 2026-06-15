# ──────────────────────────────────────────────────────────────
# tests/test_stt.py — STT Service Test Suite
# End-to-end and unit tests covering validation, limits, and
# HTTP endpoint shape.
# ──────────────────────────────────────────────────────────────

"""Tests for STT routing, guardrails, and HTTP behavior."""

import pytest

from app.core.errors import PayloadTooLargeError, UnsupportedMediaError, ValidationAppError
from app.models.loaders import WHISPER_MODEL_KEY
from app.models.registry import ModelRegistry
from app.services.stt_service import STTService


def test_oversize_upload_rejected(service: STTService) -> None:
    """Input beyond the configured cap should fail."""

    with pytest.raises(PayloadTooLargeError):
        service.transcribe(b"x" * 2048, "audio/wav")


def test_bad_mime_rejected(service: STTService) -> None:
    """Unsupported content types should fail validation."""

    with pytest.raises(UnsupportedMediaError):
        service.transcribe(b"dummy", "video/mp4")


def test_bad_language_rejected(service: STTService) -> None:
    """Invalid language hints should fail."""

    with pytest.raises(ValidationAppError):
        service.transcribe(b"dummy", "audio/wav", language="1")


def test_v1_stt_returns_valid_json(client, fake_registry: ModelRegistry) -> None:
    """POST /v1/stt should return a structured JSON response."""

    response = client.post(
        "/v1/stt",
        files={"file": ("test.wav", b"dummy_audio", "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()
    assert "text" in data
    assert "language" in data
    assert "segments" in data
    assert len(data["segments"]) == 1
    assert data["text"] == "Hello world."
    assert data["language"] == "en"

    assert fake_registry.is_loaded(WHISPER_MODEL_KEY)


def test_v1_stt_language_hint_respected(client, fake_registry: ModelRegistry) -> None:
    """The HTTP route should pass the language hint to the service."""

    response = client.post(
        "/v1/stt",
        files={"file": ("test.wav", b"dummy_audio", "audio/wav")},
        data={"language": "hi"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["language"] == "hi"

    model = fake_registry.get_model(WHISPER_MODEL_KEY)
    assert model.calls[-1][1] == "hi"  # type: ignore[attr-defined]
