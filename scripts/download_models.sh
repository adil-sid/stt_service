#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# scripts/download_models.sh — Model Weight Downloader
# Shell script to pre-download faster-whisper model weights
# from the HuggingFace Hub into the local model_store/ directory.
# Intended to be run once during initial setup or Docker image
# build so that the service starts without needing network
# access to HuggingFace at runtime.
# ──────────────────────────────────────────────────────────────

#!/usr/bin/env bash
set -euo pipefail

MODEL_STORE_DIR="${MODEL_STORE_DIR:-model_store}"
WHISPER_MODEL_SIZE="${WHISPER_MODEL_SIZE:-large-v3}"

mkdir -p "${MODEL_STORE_DIR}"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

model_store_dir = os.environ.get("MODEL_STORE_DIR", "model_store")
model_size = os.environ.get("WHISPER_MODEL_SIZE", "large-v3")

# Map standard sizes to Systran CTranslate2 repos
repo_map = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v2": "Systran/faster-whisper-large-v2",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "tiny": "Systran/faster-whisper-tiny",
}

repo_id = repo_map.get(model_size)
if not repo_id:
    print(f"Warning: Model size '{model_size}' not mapped to a known repo. Skipping download.")
    exit(0)

print(f"Downloading {repo_id} into {model_store_dir}")
snapshot_download(repo_id=repo_id, cache_dir=model_store_dir)

print("Model download complete.")
PY
