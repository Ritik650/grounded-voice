"""Fetch the model files that are too large to keep in git.

Run once after cloning, and again in the Docker build so the first request of a fresh
container doesn't pay for a download on top of warmup.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

SILERO_VAD = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    "src/silero_vad/data/silero_vad.onnx"
)
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ok      {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  fetch   {dest.relative_to(ROOT)} <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed, hard-coded hosts
    tmp.replace(dest)


def piper_url(voice: str) -> str:
    """en_US-lessac-medium -> .../en/en_US/lessac/medium/en_US-lessac-medium.onnx"""
    locale, name, quality = voice.split("-")
    return f"{PIPER_BASE}/{locale.split('_')[0]}/{locale}/{name}/{quality}/{voice}.onnx"


def main() -> int:
    from app.config import settings

    voices = sys.argv[1:] or [
        settings.piper_voice,
        settings.piper_voice_hi,
        settings.piper_voice_ta,
    ]
    print("Downloading models...")
    fetch(SILERO_VAD, MODELS / "silero_vad.onnx")
    for voice in voices:
        fetch(piper_url(voice), MODELS / "piper" / f"{voice}.onnx")
        fetch(piper_url(voice) + ".json", MODELS / "piper" / f"{voice}.onnx.json")

    # Pull the embedding + BM25 models into the fastembed cache now, for the same
    # reason: a cold container should not download anything on its first request.
    try:
        from fastembed import SparseTextEmbedding, TextEmbedding

        from app.rag import register_models

        print("  cache   embedding models")
        register_models()
        TextEmbedding(settings.embed_model)
        SparseTextEmbedding("Qdrant/bm25")
    except ImportError:
        print("  skip    embedding cache (fastembed not installed yet)")

    # Whisper, and the translator the offline backend uses for Hindi and Tamil.
    from faster_whisper.utils import download_model
    from huggingface_hub import snapshot_download

    from app.translate import MODEL_FILES

    print("  cache   speech recognition and translation models")
    for size in (settings.asr_model_size, settings.asr_english_model, settings.asr_router_model):
        if size:
            download_model(size)
    snapshot_download(settings.translation_model, allow_patterns=MODEL_FILES)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
