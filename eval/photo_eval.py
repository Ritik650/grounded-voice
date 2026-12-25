"""Ask the assistant about real photos of displays and labels.

    python -m eval.photo_eval data/photos

Put the photos in data/photos, which git ignores. To score them, add data/photos/expected.json
mapping each file name to the section it shows, or to null when it should be refused:

    {"ac-display.jpg": "daikin-ftk-b.md#E7", "fridge.jpg": null}

With GEMINI_API_KEY set the photos are sent to Gemini; --local uses only the offline reader.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm
from app.agent import Agent
from app.config import settings
from app.rag import KnowledgeBase
from app.vision import read_photo

KINDS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--local", action="store_true", help="offline reader only")
    args = parser.parse_args()
    if args.local:
        settings.gemini_api_key = ""

    photos = sorted(p for p in args.folder.glob("*") if p.suffix.lower() in KINDS)
    if not photos:
        print(f"No photos in {args.folder}.")
        return 1
    answers = args.folder / "expected.json"
    expected = json.loads(answers.read_text(encoding="utf-8")) if answers.exists() else {}

    kb = KnowledgeBase()
    kb.ingest_directory()
    agent = Agent(kb, Path(tempfile.mkdtemp()) / "tickets.jsonl")
    right = scored = 0
    for path in photos:
        start = time.perf_counter()
        sighting = read_photo(path.read_bytes(), kb.graph)
        seconds = time.perf_counter() - start
        plan = agent.plan(sighting.question) if sighting.question else None
        reply = (plan.text or "") if plan else "(asked for a clearer photo)"
        found = plan.issues[:1] if plan and not llm.is_refusal(reply) else []
        verdict = ""
        if path.name in expected:
            scored += 1
            gold = expected[path.name]
            ok = found == [gold] if gold else not found
            right += ok
            verdict = "  RIGHT" if ok else f"  WRONG, expected {gold}"
        print(f"\n{path.name} ({seconds:.1f} s){verdict}\n  read:  {sighting.seen}")
        print(f"  found: {found or 'nothing'}\n  reply: {reply[:300]}")
    print(f"\n{right} of {scored} scored photos right; {len(photos)} photos in all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
