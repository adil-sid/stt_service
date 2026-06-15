# ──────────────────────────────────────────────────────────────
# app/api/routes/stt.py — STT Endpoint
# Defines POST /v1/stt.
# Accepts a multipart/form-data upload containing the audio
# file and an optional language hint. Offloads processing to
# a worker thread so the async event loop isn't blocked.
# ──────────────────────────────────────────────────────────────

"""STT endpoint."""

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.schemas.stt import STTResponse
from app.services.stt_service import STTService

router = APIRouter(tags=["stt"])


@router.post("/v1/stt", response_model=STTResponse)
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None,
    description="ISO 639-1 language code (e.g., 'en', 'es'). Leave blank for auto-detection.",
    examples = [""]),
) -> STTResponse:
    """Transcribe an uploaded audio file using the STT service."""

    file_bytes = await file.read()
    content_type = file.content_type or "application/octet-stream"

    stt_service: STTService = request.app.state.stt_service

    # Offload blocking inference to a worker thread
    result = await run_in_threadpool(
        stt_service.transcribe,
        file_bytes=file_bytes,
        content_type=content_type,
        language=language,
    )

    return STTResponse(**result.to_dict())
