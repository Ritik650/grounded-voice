"""The 20 spoken Hindi questions through the app's own recogniser: codes, errors, time, memory.

    python -m eval.spoken_codes --hindi-model "" --json before.json      # small for everything
    python -m eval.spoken_codes --json after.json                        # the fine-tuned model

Everything is as in the running app on a CPU: preprocessing, language detection, int8, greedy
decoding with its one retry. A synthetic voice reads the questions. A code counts as right when
the assistant would act on it, however it was spelled; any other code it would act on is wrong.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.asr import RoutedASR
from app.audio import load_audio
from app.config import settings
from app.preprocess import preprocess
from eval.scoring import fault_codes, normalize, score

try:
    import psutil  # optional, for the memory figure
except ImportError:
    psutil = None

CLIPS = Path(__file__).resolve().parent.parent / "training" / "spoken-hi"


def memory_mb() -> tuple[float, float]:
    """In RAM, and set aside. Windows counts the second against its swap file even if unused."""
    if not psutil:
        return 0, 0
    info = psutil.Process().memory_info()
    return info.rss / 2**20, getattr(info, "private", info.vms) / 2**20


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hindi-model", default=settings.asr_hindi_model)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    settings.asr_hindi_model = args.hindi_model

    questions = json.loads((CLIPS / "questions.json").read_text(encoding="utf-8"))
    clips = [load_audio(CLIPS / q["file"]) for q in questions]
    before = memory_mb()
    asr = RoutedASR(device="cpu", compute_type="int8")
    if args.hindi_model and not asr.hindi:
        parser.error(f"no model in {args.hindi_model}")
    asr.transcribe(clips[0])  # the first inference is always slower

    rows, times = [], []
    for question, clip in zip(questions, clips, strict=True):
        clip = preprocess(clip)
        start = time.perf_counter()
        heard = asr.transcribe(clip)
        times.append((time.perf_counter() - start) * 1000)
        said, got = set(question["codes"]), fault_codes(heard.text)
        rows.append(
            {
                "question": question["question"],
                "heard": heard.text,
                "language": heard.language,
                "right": sorted(said & got),
                "wrong": sorted(got - said),
                "ms": round(times[-1]),
            }
        )
    used, reserved = (now - then for now, then in zip(memory_mb(), before, strict=True))
    report = {
        "hindi_model": Path(args.hindi_model).name if asr.hindi else asr.model_size,
        "clips": len(rows),
        "codes_said": sum(len(q["codes"]) for q in questions),
        "codes_right": sum(len(r["right"]) for r in rows),
        "codes_wrong_or_invented": sum(len(r["wrong"]) for r in rows),
        "heard_as_hindi": sum(r["language"] == "hi" for r in rows),
        **score([(normalize(r["question"]), normalize(r["heard"])) for r in rows]),
        "decode_ms": {
            "median": round(statistics.median(times)),
            "min": round(min(times)),
            "max": round(max(times)),
        },
        "speech_models_mb": {"in_ram": round(used), "set_aside": round(reserved)},
    }
    print(json.dumps(report))
    if args.json:
        text = json.dumps({**report, "turns": rows}, ensure_ascii=False, indent=1)
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
