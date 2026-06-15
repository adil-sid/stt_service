# STT Inference Service

Phase 1 STT microservice exposing `POST /v1/stt` and returning a JSON transcription with timestamped segments.

Uses `faster-whisper` (CTranslate2 backend) for high-performance transcription. By default, it preserves the **native-language transcript** (it does not auto-translate to English). Inference is offloaded from the FastAPI event loop through a worker thread.

## Features

- `GET /health`
- `POST /v1/stt` (multipart file upload)
- Faster-Whisper `large-v3` backend (configurable to `medium`, `small`, etc.)
- Audio preprocessing via `soundfile` and `pydub` (supports wav, mp3, webm, ogg, etc.)
- Singleton model registry with lazy loading
- Optional startup preload and warmup
- Structured JSON logging
- Docker support

## Architecture

```mermaid
graph TD
    Client(["`**Client**
    POST /v1/stt
    GET /health`"])

    subgraph FastAPI["FastAPI Application"]
        direction TB
        Lifespan["`**Lifespan Manager**
        startup / shutdown`"]
        ExcHandlers["`**Exception Handlers**
        AppError · Validation · HTTP · Unhandled`"]

        subgraph Routes["API Layer"]
            HealthRoute["`**/health**
            health.py`"]
            STTRoute["`**/v1/stt**
            stt.py`"]
        end

        Schemas["`**Schemas**
        STTResponse (Pydantic)`"]
    end

    subgraph Service["Service Layer"]
        STTService["`**STTService**
        validate MIME/size → decode → transcribe`"]
    end

    subgraph Models["Model Layer"]
        Registry["`**ModelRegistry**
        Thread-safe lazy singleton`"]
        WhisperModel["`**FasterWhisperSTTModel**
        faster-whisper (CTranslate2)`"]
    end

    subgraph Core["Core"]
        Config["`**Settings**
        pydantic-settings + .env`"]
        Logger["`**Logger**
        structlog JSON`"]
        Errors["`**Errors**
        AppError · ErrorEnvelope`"]
    end

    subgraph Utils["Utilities"]
        Audio["`**audio_utils**
        decode_audio_to_ndarray`"]
    end

    ModelStore[("model_store/")]

    Client -->|HTTP| STTRoute
    Client -->|HTTP| HealthRoute
    STTRoute -->|"run_in_threadpool"| STTService
    STTService -->|decode| Audio
    STTService -->|"get_model(key)"| Registry
    Registry -->|loads| WhisperModel
    WhisperModel ---|weights| ModelStore
    WhisperModel -->|"TranscriptionResult"| STTService
    STTService -->|"STTResponse JSON"| STTRoute
    Lifespan -->|build registry| Registry
    Config -.->|env vars| Lifespan
    Config -.->|settings| STTService
    Logger -.->|structured logs| FastAPI
    ExcHandlers -.->|error envelope| Client

    classDef api fill:#4f8cff,stroke:#2563eb,color:#fff
    classDef svc fill:#a78bfa,stroke:#7c3aed,color:#fff
    classDef mdl fill:#f59e42,stroke:#d97706,color:#fff
    classDef core fill:#6ee7b7,stroke:#059669,color:#1e293b
    classDef util fill:#fbbf24,stroke:#b45309,color:#1e293b
    classDef store fill:#94a3b8,stroke:#475569,color:#fff
    classDef client fill:#f472b6,stroke:#db2777,color:#fff

    class Client client
    class HealthRoute,STTRoute,Schemas api
    class STTService svc
    class Registry,WhisperModel mdl
    class Config,Logger,Errors core
    class Audio util
    class ModelStore store
```

## Local Development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

You must have `ffmpeg` installed on your system for `pydub` to decode formats like mp3 and webm.

For a lightweight health check without loading large model weights:

```bash
LOAD_MODELS_ON_STARTUP=false python run.py
curl http://localhost:8002/health
```

Download model weights into `model_store/`:

```bash
chmod +x scripts/download_models.sh
./scripts/download_models.sh
```

Run with model loading and warmup:

```bash
python run.py
```

## API

Health:

```bash
curl http://localhost:8002/health
```

STT Transcription (auto-detect language):

```bash
curl -X POST http://localhost:8002/v1/stt \
  -F "file=@sample.wav"
```

STT Transcription (with language hint):

```bash
curl -X POST http://localhost:8002/v1/stt \
  -F "file=@hindi_sample.mp3" \
  -F "language=hi"
```

Success response (`200 OK`):

```json
{
  "text": "नमस्ते, यह एक परीक्षण है।",
  "language": "hi",
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "नमस्ते, यह एक परीक्षण है।"
    }
  ]
}
```

Error response (`422 Unprocessable Entity` or `413 Payload Too Large`):

```json
{
  "error": {
    "code": "payload_too_large",
    "message": "Audio file exceeds maximum allowed size.",
    "details": {
      "size_bytes": 35000000,
      "max_bytes": 26214400
    }
  }
}
```

## Tests

```bash
pytest tests/ -v
```

Tests use mocked model wrappers, so they do not download weights or require a GPU.

## Docker

```bash
docker build -t stt-inference-service .
docker run --rm -p 8002:8002 --env-file .env -v "$PWD/model_store:/service/model_store" stt-inference-service
```
