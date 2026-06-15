# ──────────────────────────────────────────────────────────────
# app/models/asr_whisper.py — Faster-Whisper Model Wrapper
# Wraps the faster-whisper library (CTranslate2 backend) for
# high-performance speech-to-text inference.
#
# FasterWhisperSTTModel:
#   • load()       — instantiates WhisperModel with the
#                    configured model size, device, and compute
#                    type from the model_store directory.
#   • warmup()     — transcribes a short silent audio clip to
#                    reduce first-request latency.
#   • transcribe() — decodes audio bytes, runs Whisper inference,
#                    returns a TranscriptionResult containing the
#                    full transcript, detected language, and
#                    timestamped segments.
#
# Key design decisions:
#   • Native-language transcript — the model returns text in
#     the spoken language. We NEVER force-translate to English.
#   • Optional language hint — if provided, Whisper skips
#     auto-detection and uses the hinted language.
#   • Segment-level output — each segment has start/end
#     timestamps and text for downstream alignment.
# ──────────────────────────────────────────────────────────────

"""Faster-whisper STT model wrapper."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.errors import InferenceError, ModelLoadError
from app.core.logger import get_logger
from app.utils.audio_utils import decode_audio_to_ndarray

logger = get_logger(__name__)


@dataclass(slots=True)
class Segment:
    """A single timestamped transcription segment."""

    start: float
    end: float
    text: str


@dataclass(slots=True)
class TranscriptionResult:
    """Complete transcription output from the model."""

    text: str
    language: str
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the API response shape."""

        return {
            "text": self.text,
            "language": self.language,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text}
                for s in self.segments
            ],
        }


class FasterWhisperSTTModel:
    """Wrapper around faster-whisper for speech-to-text inference."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return whether the Whisper model is ready."""

        return self._model is not None

    def load(self) -> None:
        """Load the faster-whisper model into memory once."""

        if self.is_loaded:
            return

        try:
            from faster_whisper import WhisperModel

            # Resolve device
            device = self.settings.device
            if device == "auto":
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            # Adjust compute type for CPU
            compute_type = self.settings.whisper_compute_type
            if device == "cpu" and compute_type in ("float16", "int8_float16"):
                compute_type = "int8"

            cache_dir = str(Path(self.settings.model_store_dir).resolve())

            self._model = WhisperModel(
                self.settings.whisper_model_size,
                device=device,
                compute_type=compute_type,
                download_root=cache_dir,
                local_files_only=self.settings.local_files_only,
            )

            logger.info(
                "whisper_loaded",
                model_size=self.settings.whisper_model_size,
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            raise ModelLoadError("Failed to load faster-whisper model.") from exc

    def warmup(self) -> None:
        """Run a short warmup transcription to reduce first-request latency."""

        # Generate 1 second of silence at 16 kHz
        silence = np.zeros(16000, dtype=np.float32)
        self._run_inference(silence, language="en")

    def _run_inference(
        self,
        audio_array: np.ndarray,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Execute Whisper inference on a numpy audio array."""

        if not self.is_loaded:
            self.load()

        assert self._model is not None

        try:
            # Build transcribe kwargs
            kwargs: dict[str, Any] = {
                "beam_size": 5,
                "best_of": 5,
                "vad_filter": True,
                "vad_parameters": {
                    "min_silence_duration_ms": 500,
                },
            }

            if language:
                # Normalize language hint to primary code
                lang_hint = language.strip().lower().split("-")[0]
                kwargs["language"] = lang_hint
                # CRITICAL: never force-translate — keep native transcript
                kwargs["task"] = "transcribe"
            else:
                kwargs["task"] = "transcribe"

            segments_iter, info = self._model.transcribe(audio_array, **kwargs)

            segments: list[Segment] = []
            full_text_parts: list[str] = []

            for segment in segments_iter:
                seg_text = segment.text.strip()
                if seg_text:
                    segments.append(
                        Segment(
                            start=round(segment.start, 3),
                            end=round(segment.end, 3),
                            text=seg_text,
                        )
                    )
                    full_text_parts.append(seg_text)

            full_text = " ".join(full_text_parts)
            detected_language = info.language if info.language else "unknown"

            logger.info(
                "whisper_transcription_complete",
                language=detected_language,
                language_probability=round(info.language_probability, 3)
                if info.language_probability
                else None,
                segments=len(segments),
                chars=len(full_text),
            )

            return TranscriptionResult(
                text=full_text,
                language=detected_language,
                segments=segments,
            )
        except Exception as exc:
            raise InferenceError("Whisper transcription failed.") from exc

    def transcribe(
        self, audio_bytes: bytes, language: str | None = None
    ) -> TranscriptionResult:
        """Transcribe audio bytes and return structured result."""

        audio_array, sample_rate = decode_audio_to_ndarray(audio_bytes)

        # Resample to 16 kHz if needed (Whisper expects 16 kHz)
        if sample_rate != 16000:
            audio_array = self._resample(audio_array, sample_rate, 16000)

        return self._run_inference(audio_array, language=language)

    @staticmethod
    def _resample(
        audio: np.ndarray, orig_sr: int, target_sr: int
    ) -> np.ndarray:
        """Simple linear interpolation resampler."""

        if orig_sr == target_sr:
            return audio

        duration = len(audio) / orig_sr
        num_samples = int(duration * target_sr)
        old_indices = np.arange(len(audio))
        new_indices = np.linspace(0, len(audio) - 1, num_samples)
        return np.interp(new_indices, old_indices, audio).astype(np.float32)
