"""Retrieval and answer quality on the technician question set, one row per method.

    python -m eval.rag_eval --json eval/reports/rag-offline.json
    python -m eval.rag_eval --calibrate          # threshold sweep, development split only

Every method shares the knowledge base, the refusal threshold and the answer composer, so
a difference between rows is a difference in retrieval:

  dense / bm25 / hybrid   search with the question as asked, answer from the top section
  graph                   entity linking and traversal only; no search to fall back on
  agentic                 the assistant: routing, graph, translation, then hybrid search

recall@5   share of the gold sections among the first five retrieved
answered   the reply states every required fact (English questions, exact phrases)
refused    out-of-KB questions that were declined
false ref. answerable questions that were declined
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm
from app.agent import Agent, describe
from app.config import settings
from app.rag import KnowledgeBase

QUESTIONS = Path(__file__).parent / "questions" / "technician.jsonl"
METHODS = ("dense", "bm25", "hybrid", "graph", "agentic")


def load_questions(split: str) -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["split"] == split]


def ask(method: str, question: str, kb: KnowledgeBase, agent: Agent) -> tuple[list[str], str]:
    """(retrieved section ids, reply)"""
    if method == "agentic":
        plan = agent.plan(question)
        return plan.issues[:5], plan.text or ""
    if method == "graph":
        found = kb.graph.link(question)
        issues = found.issues or [
            i for part in found.parts for i in kb.graph.issues_fixed_with(part, found.category)
        ]
        if found.other_brand or not issues:
            return [], llm.NO_CONTEXT_REPLY
        return [i.id for i in issues][:5], " ".join(
            describe(i, question.lower()) for i in issues[:5]
        )
    sections = [c.section for c in kb.retrieve(question, k=5, mode=method)]
    if not sections or kb.similarity(question) < settings.min_similarity:
        return sections, llm.NO_CONTEXT_REPLY
    return sections, describe(kb.graph.issues[sections[0]], question.lower())


def evaluate(method: str, rows: list[dict], kb: KnowledgeBase, agent: Agent) -> dict:
    results = []
    for row in rows:
        start = time.perf_counter()
        sections, reply = ask(method, row["question"], kb, agent)
        elapsed = (time.perf_counter() - start) * 1000
        gold = row["gold"]
        results.append(
            {
                **row,
                "retrieved": sections,
                "reply": reply,
                "ms": round(elapsed, 1),
                "recall": len(set(gold) & set(sections)) / len(gold) if gold else None,
                "refused": llm.is_refusal(reply),
                "answered": all(m.lower() in reply.lower() for m in row["must_include"])
                if row["must_include"]
                else None,
            }
        )
    return {"summary": summarize(results), "results": results}


def summarize(results: list[dict]) -> dict:
    def mean(key, keep):
        values = [r[key] for r in results if keep(r) and r[key] is not None]
        return round(statistics.fmean(values), 3) if values else None

    kinds = [k for k in dict.fromkeys(r["kind"] for r in results) if "out_of_kb" not in k]
    return {
        "recall_at_5": {k: mean("recall", lambda r, k=k: r["kind"] == k) for k in kinds},
        "answered": {k: mean("answered", lambda r, k=k: r["kind"] == k) for k in kinds[:2]},
        "refused_out_of_kb": mean("refused", lambda r: not r["gold"]),
        "false_refusals": mean("refused", lambda r: bool(r["gold"])),
        "median_ms": round(statistics.median(r["ms"] for r in results), 1),
    }


def calibrate(kb: KnowledgeBase, agent: Agent) -> None:
    rows = load_questions("dev")
    print("threshold  refused_out_of_kb  false_refusals")
    for threshold in [x / 100 for x in range(76, 90)]:
        settings.min_similarity = threshold
        s = evaluate("agentic", rows, kb, agent)["summary"]
        print(f"{threshold:.2f}       {s['refused_out_of_kb']:<17}  {s['false_refusals']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()

    kb = KnowledgeBase()
    kb.ingest_directory()
    agent = Agent(kb, Path(tempfile.mkdtemp()) / "tickets.jsonl")
    agent.plan("वॉशिंग मशीन")  # load the models before anything is timed
    if args.calibrate:
        calibrate(kb, agent)
        return 0

    rows = load_questions("test")
    report = {}
    for method in args.methods.split(","):
        report[method] = evaluate(method, rows, kb, agent)
        print(f"{method:8}", json.dumps(report[method]["summary"]), flush=True)
    if args.show_errors:
        for r in report[method]["results"]:
            wrong = not r["refused"] if not r["gold"] else r["recall"] < 1 or r["answered"] is False
            if wrong or (r["gold"] and r["refused"]):
                print(
                    f"\n{r['id']} {r['question']}\n  got {r['retrieved'][:3]}\n  {r['reply'][:200]}"
                )
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
