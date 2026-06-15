import os
import sys
import traceback

os.environ["LOAD_MODELS_ON_STARTUP"] = "false"

from app.core.config import get_settings
from app.models.loaders import build_model_registry

try:
    print("Loading settings...")
    settings = get_settings()
    print("Building registry...")
    registry = build_model_registry(settings)
    print("Getting model...")
    model = registry.get_model("faster_whisper")
    print("Model initialized. Calling transcribe...")
    
    with open("test_inputs_and_outputs/Recording.wav", "rb") as f:
        file_bytes = f.read()
        
    res = model.transcribe(file_bytes, language="en")
    print("Success:")
    print(res)
except Exception as e:
    print("\n--- ERROR TRACEBACK ---")
    traceback.print_exc()
    print("-----------------------")
