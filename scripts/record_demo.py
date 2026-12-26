"""Record the published demo from the running app.

    uvicorn app.server:app --port 8000          # with the hosted settings in .env
    python scripts/record_demo.py --url ws://127.0.0.1:8000/ws

Asks every question below aloud, then presses every button its answer shows, and saves what the
server sent and when. frontend/replay.js plays it back and describes the format. The questions
are read by a synthetic voice that is not the assistant's. `--only hi-f29` records one
question again and keeps the rest. Needs ffmpeg.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio import float32_to_pcm16, resample
from app.config import ROOT, settings
from app.sarvam import TTS_SAMPLE_RATE, SarvamClient

ASKING_VOICE = "neha"
# id: (language, what is said, how the start page lists it, its meaning in English)
QUESTIONS = {
    "en-e7": ("en", "My air conditioner is showing E7. What does that mean?", None),
    "en-pump": ("en", "Which fault codes on the washer could mean I need a new drain pump?", None),
    "en-router": ("en", "The internet light on my router is orange. What should I do?", None),
    "en-other": ("en", "My Samsung fridge is showing E4. What does that mean?", None),
    "hi-e7": (
        "hi",
        "डाइकिन एसी पर E7 एरर का क्या मतलब है?",
        "Hindi: what does error E7 mean on the Daikin AC?",
    ),
    "hi-f29": (
        "hi",
        "वॉशिंग मशीन पर F29 आ रहा है, क्या करूँ?",
        "Hindi: the washing machine shows F29, what do I do?",
    ),
    "ta-f36": ("ta", "வாஷிங் மெஷினில் F36 என்றால் என்ன?", "Tamil: what is F36 on the washing machine?"),
    "ta-e7": (
        "ta",
        "ஏசியில் E7 என்று காட்டுகிறது. என்ன செய்வது?",
        "Tamil: the AC shows E7, what do I do?",
    ),
}
# What the page's buttons ask: steps, part, ticket. The same texts as NEXT in index.html.
BUTTONS = {
    "en": ("Guide me step by step", "Which part do I need?", "Create a service ticket"),
    "hi": ("चरण बताओ", "कौन सा पार्ट चाहिए?", "टिकट बनाओ"),
    "ta": ("படிப்படியாகச் சொல்லுங்கள்", "எந்த பாகம் தேவை?", "டிக்கெட் உருவாக்கு"),
}
FRAME = 512
LEAD_S = 0.3


def question_audio(text: str, language: str) -> np.ndarray:
    """Kept, because the voice reads the same words a little differently every time."""
    key = hashlib.sha256(f"{ASKING_VOICE} {text}".encode()).hexdigest()[:12]
    path = ROOT / "data" / "tmp" / f"asked-{key}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, SarvamClient().synthesize(text, language, speaker=ASKING_VOICE))
    return np.load(path)


class Recorder:
    def __init__(self, ws, out: Path, turns: dict, pause: float):
        self.ws, self.out, self.turns, self.pause = ws, out, turns, pause

    def save(self, pcm: np.ndarray) -> str:
        name = hashlib.sha256(pcm.tobytes()).hexdigest()[:12] + ".mp3"
        if not (self.out / name).exists():
            command = ["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(TTS_SAMPLE_RATE)]
            command += ["-ac", "1", "-i", "-", "-b:a", "48k", str(self.out / name)]
            subprocess.run(command, input=pcm.tobytes(), check=True)
        return name

    async def record(self, id: str, start, question: str | None = None) -> dict | None:
        """One turn, from `start()` until the server reports its timings."""
        await asyncio.sleep(self.pause)
        events, audio = [], bytearray()
        clock = time.perf_counter()
        sending = asyncio.create_task(start())
        try:
            while True:
                message = await asyncio.wait_for(self.ws.recv(), 60)
                ms = round((time.perf_counter() - clock) * 1000)
                if isinstance(message, bytes):
                    audio += message
                    events.append([ms, len(message) // 2])
                    continue
                message = json.loads(message)
                if message["type"] == "error":
                    raise RuntimeError(f"{id}: {message['message']}")
                if message["type"] != "interrupt":  # the previous turn's voice, cut short
                    events.append([ms, message])
                if message["type"] == "timings":
                    break
        finally:
            sending.cancel()
        turn = {"audio": self.save(np.frombuffer(bytes(audio), np.int16)), "events": events}
        if question:
            turn["question"] = question
        self.turns[id] = turn
        said = " ".join(
            e["text"] for _, e in events if isinstance(e, dict) and e["type"] == "reply"
        )
        heard = [e["text"] for _, e in events if isinstance(e, dict) and e["type"] == "final"]
        partials = sum(isinstance(e, dict) and e["type"] == "partial" for _, e in events)
        first = next((e for _, e in events if isinstance(e, dict) and e["type"] == "reply"), {})
        print(f"{id:18} {heard} ({partials} partial) -> {said}", flush=True)
        return first

    async def speak(self, id: str, language: str, text: str) -> dict:
        voice = question_audio(text, language)
        voice = np.concatenate([np.zeros(int(LEAD_S * TTS_SAMPLE_RATE), np.int16), voice])
        heard = resample(voice.astype(np.float32) / 32768, TTS_SAMPLE_RATE, settings.sample_rate)
        noise = np.random.default_rng(0).standard_normal(settings.sample_rate * 30) * 0.0005
        pcm = float32_to_pcm16(np.concatenate([heard, noise.astype(np.float32)]))

        async def microphone() -> None:
            clock = time.perf_counter()
            for n in range(len(pcm) // 2 // FRAME):
                late = clock + n * FRAME / settings.sample_rate - time.perf_counter()
                await asyncio.sleep(max(0, late))
                await self.ws.send(pcm[n * FRAME * 2 : (n + 1) * FRAME * 2])

        return await self.record(id, microphone, self.save(voice))

    async def tap(self, id: str, text: str, language: str) -> dict:
        message = json.dumps({"type": "text", "text": text, "language": language})
        return await self.record(id, lambda: self.ws.send(message))

    async def everything(self, id: str, language: str, text: str) -> None:
        """The question, then each button that can be reached from its answer."""
        first = await self.speak(id, language, text)
        if len(first.get("faults") or []) != 1:
            return  # the page offers no buttons for several faults, or for none
        steps, part, ticket = BUTTONS[language]
        await self.tap(f"{id}/part", part, language)
        total = (await self.tap(f"{id}/step1", steps, language))["step"][1]
        for n in range(1, total + 1):
            await self.tap(f"{id}/repeat{n}", "repeat", language)
            if n > 1:
                await self.tap(f"{id}/back{n - 1}", "back", language)
                await self.tap(f"{id}/step{n}", "next", language)  # where it was before "back"
            await self.tap(f"{id}/step{n + 1}" if n < total else f"{id}/done", "next", language)
        await self.tap(f"{id}/ticket", ticket, language)

        def leads(turn: str, buttons: dict[str, str]) -> None:
            self.turns[f"{id}{turn}"]["next"] = {k: f"{id}/{v}" for k, v in buttons.items()}

        for turn in ("", "/part"):
            leads(turn, {steps: "step1", part: "part", ticket: "ticket"})
        for n in range(1, total + 1):
            buttons = {"repeat": f"repeat{n}", "next": f"step{n + 1}" if n < total else "done"}
            if n > 1:
                buttons["back"] = f"back{n - 1}"
            for turn in ("step", "repeat", "back"):
                if f"{id}/{turn}{n}" in self.turns:
                    leads(f"/{turn}{n}", buttons)
        leads("/done", {ticket: "ticket"})


async def run(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "recording.json"
    old = json.loads(path.read_text("utf-8")) if path.exists() else {"turns": {}}
    chosen = args.only.split(",") if args.only else list(QUESTIONS)
    kept = set(QUESTIONS) - set(chosen)
    turns = {k: v for k, v in old["turns"].items() if k.split("/")[0] in kept}
    for id in chosen:
        language, text, _ = QUESTIONS[id]
        async with websockets.connect(args.url, max_size=None) as ws:
            while (ready := json.loads(await ws.recv()))["type"] != "ready":
                pass
            await Recorder(ws, args.out, turns, args.pause).everything(id, language, text)
        listed = [
            {"turn": id, "text": text} | ({"note": note} if note else {})
            for id, (_, text, note) in QUESTIONS.items()
            if id in turns
        ]
        recording = {"ready": ready, "questions": listed, "turns": turns}
        path.write_text(json.dumps(recording, ensure_ascii=False, separators=(",", ":")), "utf-8")
    used = {turn.get(k) for turn in turns.values() for k in ("audio", "question")}
    for file in args.out.glob("*.mp3"):
        if file.name not in used:
            file.unlink()
    size = sum(f.stat().st_size for f in args.out.iterdir())
    print(f"{len(turns)} turns, {size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--out", type=Path, default=Path("demo"))
    parser.add_argument(
        "--pause",
        type=float,
        default=5.0,
        help="seconds between turns: free Gemini allows about 15 requests a minute",
    )
    parser.add_argument("--only", help="comma-separated ids of the questions to record again")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
