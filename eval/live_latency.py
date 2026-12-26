"""Latency of the running server, as a client hears it, with time per stage.

    uvicorn app.server:app --port 8000
    python -m eval.live_latency --json eval/reports/live-latency.json

Twenty spoken questions per language are streamed at real-time pace, like a microphone.
Two moments are timed. `sound` is the first audio of any kind, which in Hindi and Tamil may be
the "checking the manual" line. `answer` is when the answer itself is heard: its first audio
byte, or the end of that line if it is still playing. Each is timed from two starts:

  endpoint_to_*   from the server announcing "speech_end", as the README has always quoted.
  silence_to_*    from the last sample of speech. What a person waits. It includes the 600 ms
                  of silence needed to decide they have finished.

Work done early, during that silence, improves the first number more than the second, so
quoting only the first would flatter it. The clips are synthesised with Piper and cached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio import float32_to_pcm16, load_audio, resample, write_wav

CLIPS = Path("data/eval/live")
FRAME = 512
CLOCKS = ("endpoint_to_sound", "endpoint_to_answer", "silence_to_sound", "silence_to_answer")
CODES = ("E7", "U4", "A5", "F13", "F24", "E3")
TEMPLATES = {"hi": "एरर कोड {} का क्या मतलब है?", "ta": "பிழைக் குறியீடு {} என்றால் என்ன?"}


def questions(language: str, count: int, path: Path | None) -> list[str]:
    if path:
        return path.read_text(encoding="utf-8").splitlines()[:count]
    file = Path(__file__).parent / "questions" / "technician.jsonl"
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    kinds = {"en": ("single",), "hi": ("hindi",), "ta": ("tamil",)}[language]
    texts = [r["question"] for r in rows if r["kind"] in kinds and r["split"] == "test"]
    texts += [TEMPLATES[language].format(c) for c in CODES] if language in TEMPLATES else []
    return texts[:count]


def clips(texts: list[str], prefix: str) -> list[np.ndarray]:
    """Speech with its trailing silence trimmed, so "end of speech" is the last sample."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    tts, out = None, []
    for i, text in enumerate(texts):
        path = CLIPS / f"{prefix}-{i:02}.wav"
        if not path.exists():
            if tts is None:
                from app.tts import TTS

                tts = TTS("piper")
            audio = tts.synthesize(text).astype(np.float32) / 32767
            audio = resample(audio, tts.sample_rate, 16_000)
            loud = np.flatnonzero(np.abs(audio) > 0.01)
            write_wav(path, audio[: loud[-1] + 1], 16_000)
        out.append(load_audio(path))
    return out


async def turn(ws, audio: np.ndarray) -> dict:
    noise = np.random.default_rng(0).standard_normal(16_000 * 3).astype(np.float32) * 0.0005
    stream = np.concatenate([noise[:8000], audio, noise])
    pcm, speech_end = float32_to_pcm16(stream), 8000 + len(audio)
    result: dict = {"reply": []}
    checking_ms = 0.0
    clock = time.perf_counter()

    async def speak() -> None:
        for n, start in enumerate(range(0, len(stream), FRAME)):
            await asyncio.sleep(max(0, clock + n * FRAME / 16_000 - time.perf_counter()))
            await ws.send(pcm[start * 2 : (start + FRAME) * 2])

    mic = asyncio.create_task(speak())
    try:
        while "timings" not in result:
            message = await asyncio.wait_for(ws.recv(), 60)
            now = (time.perf_counter() - clock) * 1000
            if isinstance(message, bytes):
                result.setdefault("sound_at", now)
                if not result["reply"]:  # the checking line
                    checking_ms += len(message) / 2 / 22_050 * 1000
                elif "answer_at" not in result:
                    result["answer_at"] = max(now, result["sound_at"] + checking_ms)
                continue
            message = json.loads(message)
            kind = message["type"]
            if kind == "vad" and message["state"] == "speech_end":
                result["endpoint_at"] = now
            elif kind == "final":
                result["heard"] = message["text"]
                result["language"] = message.get("language")
            elif kind == "reply":
                result["reply"].append(message["text"])
            elif kind == "timings":
                result["timings"] = {k: v for k, v in message.items() if k != "type"}
    finally:
        mic.cancel()
    for moment in ("sound", "answer"):
        at = result[f"{moment}_at"]
        result[f"endpoint_to_{moment}"] = round(at - result["endpoint_at"])
        result[f"silence_to_{moment}"] = round(at - speech_end / 16)
    return result


def spread(values: list[float]) -> dict:
    return {
        "median": round(statistics.median(values)),
        "min": round(min(values)),
        "max": round(max(values)),
        "n": len(values),
    }


def summarize(turns: list[dict]) -> dict:
    summary = {k: spread([t[k] for t in turns]) for k in CLOCKS}
    stages = dict.fromkeys(k for t in turns for k in t["timings"])
    summary["stages"] = {k: spread([t["timings"].get(k, 0) for t in turns]) for k in stages}
    return summary


async def run(args) -> dict:
    report = {}
    for language in args.languages.split(","):
        texts = questions(language, args.count, args.questions)
        audio = clips(texts, args.questions.stem if args.questions else language)
        turns = []
        async with websockets.connect(args.url, max_size=None) as ws:
            while json.loads(await ws.recv())["type"] != "ready":  # it may still be warming
                pass
            for text, clip in zip(texts, audio, strict=True):
                try:
                    result = await turn(ws, clip)
                except TimeoutError:
                    result = None
                if result:
                    turns.append({"question": text, **result})
                else:
                    print("no answer:", text)
                await ws.send(json.dumps({"type": "reset"}))
                await asyncio.sleep(0.3)
                while True:  # drop anything left over from this turn
                    try:
                        await asyncio.wait_for(ws.recv(), 0.05)
                    except TimeoutError:
                        break
        report[language] = {**summarize(turns), "turns": turns}
        shown = {k: v for k, v in report[language].items() if k != "turns"}
        print(language, json.dumps(shown), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--languages", default="en,hi,ta")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--questions", type=Path, help="one question per line, instead")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = asyncio.run(run(args))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
