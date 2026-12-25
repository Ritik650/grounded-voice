"""Check the held-out questions, then run them once and report them on their own.

    python -m eval.held_out --sections     # the section names that `gold` can use
    python -m eval.held_out --check        # look for mistakes in the file, run nothing
    python -m eval.held_out                # needs GEMINI_API_KEY

These questions are never used for tuning. See eval/questions/README.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT
from app.rag import KnowledgeBase

QUESTIONS = Path(__file__).parent / "questions" / "held_out.jsonl"
REPORT = ROOT / "eval" / "reports" / "held-out.json"


def problems(lines: list[str], sections: set[str]) -> list[str]:
    found, ids = [], set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            found.append(f"line {number}: not valid JSON ({exc})")
            continue
        if row["id"] in ids:
            found.append(f"line {number}: id {row['id']} is used twice")
        ids.add(row["id"])
        if row["question"].strip():
            found += [
                f"line {number}: no section called {g!r}" for g in row["gold"] if g not in sections
            ]
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sections", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    kb = KnowledgeBase()
    kb.ingest_directory()
    sections = kb.graph.issues
    if args.sections:
        print(*sections, sep="\n")
        return 0
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    if found := problems(lines, set(sections)):
        print(*found, sep="\n")
        return 1
    filled = sum(bool(json.loads(line)["question"].strip()) for line in lines if line.strip())
    print(f"{filled} of {len(lines)} questions filled in, no mistakes found.")
    if args.check or not filled:
        return 0
    command = [sys.executable, "-m", "eval.llm_ablation", "--questions", str(QUESTIONS)]
    return subprocess.call([*command, "--methods", "agentic,hybrid", "--json", str(REPORT)])


if __name__ == "__main__":
    raise SystemExit(main())
