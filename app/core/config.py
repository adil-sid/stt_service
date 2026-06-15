# ──────────────────────────────────────────────────────────────
# app/core/config.py — Application Settings
# Pydantic-settings based Settings class that loads all
# configuration from environment variables / .env file.
# Defines:
#   • Whisper model size (large-v3, medium, small, etc.)
#   • CTranslate2 compute type (float16, int8, float32)
#   • Compute device (cpu / cuda / auto)
#   • Audio upload limits (max bytes, allowed MIME types)
#   • Server host and port
# The Settings instance is cached via @lru_cache so it is
# created exactly once and reused across the application.
# ──────────────────────────────────────────────────────────────

"""Environment-driven application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "stt-inference-service"
    app_version: str = "0.1.0"
    environment: str = "local"
    log_level: str = "INFO"

    host: str = "0.0.0.0"
    port: int = 8002

    model_store_dir: Path = Field(default=Path("model_store"))
    whisper_model_size: str = "large-v3"
    whisper_compute_type: Literal[
        "float16", "int8", "int8_float16", "float32"
    ] = "float16"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    load_models_on_startup: bool = True
    warmup_on_startup: bool = True
    local_files_only: bool = False

    max_audio_upload_bytes: int = Field(
        default=25 * 1024 * 1024, ge=1024, description="Max upload size in bytes"
    )
    allowed_content_types: list[str] = [
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/mp4",
        "audio/x-m4a",
        "audio/webm",
        "audio/ogg",
        "audio/flac",
    ]

    @field_validator("allowed_content_types", mode="before")
    @classmethod
    def parse_csv_content_types(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached settings so all modules share the same configuration."""

    return Settings()
