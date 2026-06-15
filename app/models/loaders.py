# ──────────────────────────────────────────────────────────────
# app/models/loaders.py — Model Registry Wiring
# Provides build_model_registry() which constructs a
# ModelRegistry instance and registers lazy-loading factory
# functions for each supported model key:
#   • "faster_whisper" → FasterWhisperSTTModel
# Models are not instantiated until first access, keeping
# startup fast when only a subset of models is needed.
# ──────────────────────────────────────────────────────────────

"""Model registry wiring."""

from app.core.config import Settings
from app.models.registry import ModelRegistry
from app.models.stt_faster_whisper import FasterWhisperSTTModel

WHISPER_MODEL_KEY = "faster_whisper"


def build_model_registry(settings: Settings) -> ModelRegistry:
    """Build the STT model registry with lazy singleton loaders."""

    registry = ModelRegistry()
    registry.register_loader(WHISPER_MODEL_KEY, lambda: FasterWhisperSTTModel(settings))
    return registry
