"""WER against noise level, with and without preprocessing.

    python -m eval.noise_eval --language en --device cuda --json eval/reports/noise-en.json

Noise is babble: other FLEURS speakers mixed together, which is the hard case for a
technician in a customer's home and the one spectral methods handle worst. White noise
would flatter the denoiser. `--noise fan` uses low-frequency-weighted stationary noise
instead, close to an appliance running, which is the case denoising should win.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.asr import ASR
from app.audio import load_audio
from app.preprocess import preprocess
from eval import fleurs
from eval.multilingual_wer import evaluate

MODES = ("off", "normalize", "denoise")


def make_noise(kind: str, length: int, seed: int, speakers: list[np.ndarray]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "fan":
        spectrum = np.fft.rfft(rng.standard_normal(length))
        freqs = np.fft.rfftfreq(length, 1 / 16_000)
        return np.fft.irfft(spectrum / np.sqrt(np.maximum(freqs, 50)), length)
    noise = np.zeros(length)
    for i in rng.choice(len(speakers), size=6, replace=False):
        voice = speakers[i] / (np.sqrt(np.mean(speakers[i] ** 2)) + 1e-9)
        offset = int(rng.integers(len(voice)))
        noise += np.resize(np.roll(voice, offset), length)
    return noise


def mix(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ratio = np.mean(clean**2) / (np.mean(noise**2) * 10 ** (snr_db / 10))
    mixed = clean + noise * np.sqrt(ratio)
    return (mixed / max(1.0, np.abs(mixed).max())).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="en")
    parser.add_argument("--noise", default="babble", choices=["babble", "fan"])
    parser.add_argument("--snrs", default="clean,20,10,5")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    # Babble comes from a different language's clips, so it never contains the words
    # being scored.
    other = "hi" if args.language != "hi" else "en"
    speakers = [load_audio(p) for p, _ in fleurs.load(other, 100)[:30]]
    compute = "int8_float16" if args.device == "cuda" else "int8"
    asr = ASR(model_size=args.model, device=args.device, compute_type=compute)

    rows = []
    for snr in args.snrs.split(","):
        for mode in MODES:

            def degrade(audio, path, snr=snr, mode=mode):
                if snr != "clean":
                    seed = zlib.crc32(path.name.encode())  # same noise for every mode
                    noise = make_noise(args.noise, len(audio), seed, speakers)
                    audio = mix(audio, noise, float(snr))
                return preprocess(audio, mode)

            result = evaluate(asr, args.language, args.limit, degrade)
            row = {"snr_db": snr, "preprocess": mode, **result}
            rows.append(row)
            print(json.dumps(row), flush=True)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {"model": asr.model_size, "device": args.device, "noise": args.noise}
        args.json.write_text(json.dumps({**report, "results": rows}, indent=2) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
