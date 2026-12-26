"""Record yourself asking the 20 Hindi questions that eval/spoken_codes.py --recorded scores.

    pip install sounddevice
    python -m eval.record_codes            # carries on where you stopped
    python -m eval.record_codes --only 7   # record question 7 again

Say each code the way you would at work: "ई सात", "ई सेवन" and "ई seven" are all fine. Do not
speak more clearly than usual. The recordings go to data/recordings/, which git ignores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio import write_wav
from app.config import settings
from eval.spoken_codes import RECORDED, RECORDINGS


def record() -> np.ndarray:
    """Everything the default microphone hears until Enter is pressed."""
    import sounddevice as sd

    blocks: list[np.ndarray] = []
    with sd.InputStream(
        samplerate=settings.sample_rate,
        channels=1,
        dtype="float32",
        callback=lambda data, *_: blocks.append(data[:, 0].copy()),
    ):
        input("   Recording. Press Enter when you have finished. ")
    return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)


def problem(audio: np.ndarray) -> str | None:
    """Why this recording should be made again; None if it is usable."""
    if len(audio) < settings.sample_rate:
        return "That was shorter than a second."
    peak = float(np.abs(audio).max())
    if peak < 0.02:
        return "I can hardly hear anything. Is the right microphone switched on?"
    if peak > 0.99:
        return "That was too loud and is distorted. Move back a little."
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, metavar="N", help="record question N again")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import sounddevice as sd
    except ImportError:
        parser.error("this needs the microphone package: pip install sounddevice")

    questions = json.loads(RECORDED.read_text(encoding="utf-8"))
    if args.only and not 1 <= args.only <= len(questions):
        parser.error(f"there are questions 1 to {len(questions)}")
    for number, question in enumerate(questions, 1):
        path = RECORDINGS / question["file"]
        if number != args.only if args.only else path.exists():
            continue
        print(f"\n{number} of {len(questions)}\n\n   {question['question']}\n")
        while True:
            if input("   Press Enter to start (q to stop for now). ").strip().lower() == "q":
                return 0
            audio = record()
            if trouble := problem(audio):
                print(f"   {trouble} Let's do it again.")
                continue
            choice = input("   Enter to keep it, p to hear it, r to do it again. ").strip().lower()
            if choice == "p":
                sd.play(audio, settings.sample_rate)
                sd.wait()
                choice = input("   Enter to keep it, r to do it again. ").strip().lower()
            if choice != "r":
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(path, audio, settings.sample_rate)

    left = [q for q in questions if not (RECORDINGS / q["file"]).exists()]
    print(f"\n{len(left)} still to record." if left else "\nAll 20 are recorded. Thank you!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
