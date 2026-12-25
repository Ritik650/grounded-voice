"""CPU decode time per ASR model on question-length speech, one utterance at a time.

    python -m eval.asr_latency --models routed,small,deepdml/faster-whisper-large-v3-turbo-ct2

Clips are synthesised questions of 2-5 s, because that is what users say; FLEURS clips
average about 11 s and would overstate the wait. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.asr import ASR, RoutedASR
from app.audio import resample
from app.tts import TTS
from eval.rag_eval import load_questions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="small")
    parser.add_argument("--per-language", type=int, default=6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    tts, clips = TTS(), {}
    for kind, language in (("single", "en"), ("hindi", "hi"), ("tamil", "ta")):
        rows = [r for r in load_questions("test") if r["kind"] == kind][: args.per_language]
        clips[language] = [
            resample(
                tts.synthesize(r["question"]).astype(np.float32) / 32767, tts.sample_rate, 16_000
            )
            for r in rows
        ]
    report = []
    for model in args.models.split(","):
        if model == "routed":  # what the assistant runs
            asr = RoutedASR(device="cpu", compute_type="int8")
        else:
            asr = ASR(model_size=model, device="cpu", compute_type="int8")
        asr.transcribe(clips["en"][0])
        asr.transcribe(clips["hi"][0])
        for language, audio in clips.items():
            times = []
            for clip in audio:
                start = time.perf_counter()
                asr.transcribe(clip)
                times.append((time.perf_counter() - start) * 1000)
            row = {
                "model": model,
                "language": language,
                "median_ms": round(statistics.median(times)),
                "max_ms": round(max(times)),
                "mean_clip_s": round(statistics.fmean(len(c) for c in audio) / 16_000, 1),
            }
            report.append(row)
            print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
