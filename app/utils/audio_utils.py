# ──────────────────────────────────────────────────────────────
# app/utils/audio_utils.py — Audio Processing Helpers
# Pure-function utilities for pre-processing incoming audio:
#   • decode_audio_to_ndarray(file_bytes) — uses soundfile and
#     pydub (ffmpeg) to decode arbitrary audio bytes (wav, mp3,
#     webm, ogg) into a float32 mono numpy array and returns it
#     along with its original sample rate.
# ──────────────────────────────────────────────────────────────

"""Audio decoding and processing utilities."""

import io
from typing import Any

import numpy as np


def decode_audio_to_ndarray(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """
    Decode an audio file byte stream into a mono float32 numpy array.
    Supports WAV, MP3, WebM, OGG, FLAC via pydub and soundfile.

    Returns:
        tuple[np.ndarray, int]: (audio_array, sample_rate)
    """

    import soundfile as sf
    from pydub import AudioSegment

    try:
        # First, try decoding directly with soundfile (fast path for WAV/FLAC/OGG)
        with io.BytesIO(audio_bytes) as audio_file:
            data, sample_rate = sf.read(audio_file)
            return _ensure_mono_float32(data), sample_rate
    except Exception:
        # If soundfile fails, fallback to pydub (handles MP3, WebM, MP4, etc.)
        try:
            with io.BytesIO(audio_bytes) as audio_file:
                audio_segment = AudioSegment.from_file(audio_file)

                # Convert to mono and get raw data
                audio_segment = audio_segment.set_channels(1)
                sample_rate = audio_segment.frame_rate
                samples = np.array(audio_segment.get_array_of_samples())

                # Convert integer samples to float32 in [-1.0, 1.0] range
                if audio_segment.sample_width == 2:
                    samples = samples.astype(np.float32) / 32768.0
                elif audio_segment.sample_width == 4:
                    samples = samples.astype(np.float32) / 2147483648.0
                else:
                    samples = samples.astype(np.float32)

                return samples, sample_rate
        except Exception as exc:
            raise ValueError(f"Failed to decode audio bytes: {str(exc)}") from exc


def _ensure_mono_float32(waveform: np.ndarray) -> np.ndarray:
    """Ensure the numpy array is mono (1D) and float32."""

    samples = waveform.astype(np.float32)
    if samples.ndim == 2:
        # Average channels to mono
        samples = np.mean(samples, axis=1)
    elif samples.ndim > 2:
        samples = samples.squeeze()
        if samples.ndim == 2:
            samples = np.mean(samples, axis=1)
    return samples
