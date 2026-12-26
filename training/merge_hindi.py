"""Merge the LoRA adapter from Kaggle into Whisper small and convert it for faster-whisper.

    pip install torch transformers peft ctranslate2      # in an environment of its own
    python training/merge_hindi.py whisper-hindi-lora.zip

Writes models/whisper-small-hi (int8, about 250 MB). The app downloads the published copy; to use
this one instead, set ASR_HINDI_MODEL=models/whisper-small-hi.
It needs about 2 GB of free disk space and 2 GB of memory while it runs. The app itself
needs none of these packages.
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import torch
from ctranslate2.converters import TransformersConverter
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import WhisperForConditionalGeneration

BASE, REVISION = "openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"
OUT = Path(__file__).resolve().parent.parent / "models" / "whisper-small-hi"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--base", type=Path, help="a folder that already holds the base model")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    base = args.base or Path(
        snapshot_download(BASE, revision=REVISION, allow_patterns=["*.json", "model.safetensors"])
    )
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(tmp, [n for n in z.namelist() if n.startswith("adapter/")])
        model = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
        model = PeftModel.from_pretrained(model, Path(tmp) / "adapter").merge_and_unload()
        merged = Path(tmp) / "merged"
        model.half().save_pretrained(merged)
        del model
        # The merged folder has no tokenizer: training did not change it.
        for path in base.glob("*.json"):
            if not (merged / path.name).exists():
                (merged / path.name).write_bytes(path.read_bytes())
        TransformersConverter(
            str(merged), copy_files=["tokenizer.json", "preprocessor_config.json"]
        ).convert(str(args.out), quantization="int8", force=True)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
