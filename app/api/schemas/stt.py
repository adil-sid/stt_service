# ──────────────────────────────────────────────────────────────
# app/api/schemas/stt.py — STT API Schemas
# Defines the response shape for POST /v1/stt.
# Mirrors the FasterWhisperSTTModel output shape exactly.
# ──────────────────────────────────────────────────────────────

"""STT API response schemas."""

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """A single timestamped transcription segment."""

    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str = Field(..., description="Transcribed text for this segment")


class STTResponse(BaseModel):
    """Response schema for POST /v1/stt."""

    text: str = Field(..., description="Full transcribed text")
    language: str = Field(..., description="Detected or hinted language code")
    segments: list[Segment] = Field(default_factory=list, description="Timestamped segments")
