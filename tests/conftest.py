# ──────────────────────────────────────────────────────────────
# tests/conftest.py — Pytest Fixtures & Test Configuration
# Shared test infrastructure for the STT service test suite.
# ──────────────────────────────────────────────────────────────
"""Pytest fixtures for the STT service."""

from collections.abc import Generator
import os

os.environ["LOAD_MODELS_ON_STARTUP"] = "false"
os.environ["WARMUP_ON_STARTUP"] = "false"
os.environ["MAX_AUDIO_UPLOAD_BYTES"] = "1024"

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.models.loaders import WHISPER_MODEL_KEY
from app.models.registry import ModelRegistry
from app.models.asr_whisper import TranscriptionResult, Segment
from app.services.stt_service import STTService


class FakeSTTModel:
    """Deterministic test double implementing STTModel."""

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str | None]] = []
        self.loaded = False

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.loaded = True

    def warmup(self) -> None:
        pass

    def transcribe(self, audio_bytes: bytes, language: str | None = None) -> TranscriptionResult:
        self.calls.append((audio_bytes, language))
        return TranscriptionResult(
            text="Hello world.",
            language=language or "en",
            segments=[Segment(start=0.0, end=1.0, text="Hello world.")],
        )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        load_models_on_startup=False,
        warmup_on_startup=False,
        max_audio_upload_bytes=1024,
    )


@pytest.fixture
def fake_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.whisper_model = FakeSTTModel()  # type: ignore[attr-defined]
    registry.register_loader(WHISPER_MODEL_KEY, lambda: registry.whisper_model)  # type: ignore[attr-defined]
    return registry


@pytest.fixture
def service(fake_registry: ModelRegistry, settings: Settings) -> STTService:
    return STTService(registry=fake_registry, settings=settings)


@pytest.fixture
def client(fake_registry: ModelRegistry, settings: Settings) -> Generator[TestClient, None, None]:
    with TestClient(app) as test_client:
        test_client.app.state.model_registry = fake_registry
        test_client.app.state.stt_service = STTService(registry=fake_registry, settings=settings)
        yield test_client
