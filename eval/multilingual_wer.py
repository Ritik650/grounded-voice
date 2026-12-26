"""WER, CER and language-detection accuracy per language on FLEURS.

The language is always detected, never given, because that is what the assistant does.
A clip whose language is misdetected is therefore scored on the wrong-language text.

    python -m eval.multilingual_wer --model small --device cuda --json eval/reports/x.json

WER flatters nobody in Tamil: it is agglutinative, so one wrong suffix costs a whole long
word. CER is the fairer number across languages and is reported next to it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.asr import ASR
from app.audio import load_audio
from app.config import settings
from eval import fleurs
from eval.batched import transcribe_batch
from eval.scoring import normalize, score


def evaluate(asr: ASR, language: str, limit: int, transform=None) -> dict:
    """`transform` maps clip audio to the audio ASR sees (noise, preprocessing)."""
    samples = fleurs.load(language, limit)
    clips = [load_audio(path) for path, _ in samples]
    seconds = sum(len(c) for c in clips) / 16_000
    if transform is not None:
        clips = [transform(c, path) for c, (path, _) in zip(clips, samples, strict=True)]
    hosted = isinstance(asr, SarvamRecognizer)
    heard = asr.transcribe_all(clips) if hosted else transcribe_batch(asr, clips)
    pairs = [
        (normalize(ref), normalize(text))
        for (_, ref), (text, _) in zip(samples, heard, strict=True)
    ]
    return {
        "language": language,
        "n": len(pairs),
        "audio_minutes": round(seconds / 60, 1),
        **score(pairs),
        "language_id_accuracy": round(sum(c == language for _, c in heard) / len(heard), 4),
        "clips": [
            {"clip": path.name, "reference": ref, "heard": text, "detected": code}
            for (path, _), (ref, text), (_, code) in zip(samples, pairs, heard, strict=True)
        ],
    }


class SarvamRecognizer:
    """Sarvam's hosted recogniser over a list of clips, with the language left to it."""

    def __init__(self):
        from app.sarvam import SarvamClient

        self.client = SarvamClient()
        self.model_size = settings.sarvam_stt_model
        self.latencies: list[float] = []

    def transcribe_all(self, clips) -> list[tuple[str, str]]:
        return [self._one(clip) for clip in clips]

    def _one(self, clip) -> tuple[str, str]:
        import httpx

        for attempt in range(8):
            start = time.perf_counter()
            try:
                text, code = self.client.transcribe(clip)
            except httpx.HTTPStatusError as exc:
                # Never replaced by another engine: that would score a mixture.
                if exc.response.status_code not in (429, 500, 502, 503) or attempt == 7:
                    raise
                time.sleep(min(60, 2**attempt))
                continue
            self.latencies.append(time.perf_counter() - start)
            return text, code or "other"
        raise RuntimeError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--engine", choices=["whisper", "sarvam"], default="whisper")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default=None)
    parser.add_argument("--languages", default="en,hi,ta")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    compute = args.compute_type or ("int8_float16" if args.device == "cuda" else "int8")
    if args.engine == "sarvam":
        asr = SarvamRecognizer()
    else:
        asr = ASR(model_size=args.model, device=args.device, compute_type=compute)
    rows = []
    for language in args.languages.split(","):
        row = evaluate(asr, language, args.limit)
        rows.append(row)
        shown = {k: v for k, v in row.items() if k != "clips"}
        print(json.dumps({"model": asr.model_size, **shown}), flush=True)

    if args.engine == "sarvam":
        print(f"median request {statistics.median(asr.latencies):.2f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "dataset": "FLEURS test",
            "model": asr.model_size,
            "device": "hosted" if args.engine == "sarvam" else args.device,
            "compute_type": None if args.engine == "sarvam" else compute,
            "results": rows,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
