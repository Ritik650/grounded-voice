"""The retrieval ablation again, with Gemini writing the answer for every method.

    python -m eval.llm_ablation --json eval/reports/rag-gemini.json
    python -m eval.llm_ablation --questions eval/questions/held_out.jsonl --methods agentic

Each method hands Gemini the passages it found and the same prompt the assistant uses, so a
difference between rows is a difference in what was found. There is no fallback here: when
Gemini is rate limited the run waits and asks again, and a question it never answers is
reported as failed, never filled in by another method. Waiting does not help once the daily
quota is gone; a later run repeats only what is missing, since every reply is cached.

`agentic` runs the assistant's own code path. Some of its replies involve no model by design
(refusing an unknown code, asking which device); those are counted separately.

A second model then judges each answer:
  faithful  share of the answer's factual claims that the retrieved passages support
  correct   the answer agrees with the gold section (the judge decides) and states every listed
            fact. Code looks for the facts. One it does not find may be there in synonyms: the
            judge then sees the replies of all methods side by side, once per question, so the
            same wording cannot pass for one method and fail for another.
Refusals make no claims, so they are left out of `faithful`, and count as wrong for `correct`
when the question had an answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm
from app.agent import Agent, Plan, render_context
from app.config import ROOT, settings
from app.language import phrase
from app.quantities import NUMBER_VALUES, numbers_in
from app.rag import Chunk, KnowledgeBase
from eval.rag_eval import METHODS, load_questions

CACHE = ROOT / "data" / "eval" / "llm-cache"
RETRY = (429, 500, 502, 503, 504)
SPACING_S = 4.2  # the free tier allows about 15 requests a minute per model

# "stated" is no longer used: judged one reply at a time, the same wording passed for one method
# and failed for another, so accept_synonyms decides it. The prompt keeps asking because a new
# prompt would discard every cached verdict, and a full set is most of a day's free quota.
JUDGE = """You are checking a voice assistant for repair technicians.

QUESTION: {question}

PASSAGES the assistant was given:
{context}

REFERENCE, the correct manual section(s):
{gold}

ANSWER: {answer}

PHRASES: {phrases}

Reply with JSON only:
{{"claims": <number of separate factual claims in ANSWER>,
 "supported": <how many of those claims PASSAGES directly support>,
 "agrees": <true if ANSWER responds to QUESTION and nothing in it contradicts REFERENCE. Wording,
 language and numbers written as words do not matter. Leaving something out is not a
 contradiction, and when REFERENCE has several sections, giving one that fits is enough>,
 "stated": <a list with true or false for each of PHRASES in order: true only if ANSWER says the
 same thing in the same words or in clear synonyms, not if it is merely related>,
 "problem": "<the first unsupported or contradicting claim, or empty>"}}"""


SYNONYMS = """A repair technician asked: {question}

FACT: "{fact}"

Several assistants replied:
{replies}

Which replies state FACT, in the same words or in clear synonyms? A reply that is only related to
FACT, or leaves it out, does not. Judge every reply by the same standard: replies that word this
point alike must get the same verdict.

Reply with JSON only: {{"stating": [<numbers of the replies that state FACT>]}}"""

_CODE = re.compile(rf"\b([A-Z])[\s-]+(\d+|(?:(?:{'|'.join(NUMBER_VALUES)})\b[\s-]*){{1,2}})")


def _join_codes(text: str) -> str:
    """ "F zero four", "F twenty-six" and "E 6" as F04, F26 and E6: replies are written to be
    spoken, and some spell the codes out."""

    def join(match: re.Match) -> str:
        letter, number = match.groups()
        if not number.isdigit():
            values = [NUMBER_VALUES[w] for w in re.findall(r"[a-z]+", number)]
            tens = len(values) == 2 and values[0] >= 20
            number = str(sum(values)) if tens else "".join(map(str, values))
        return f"{letter}{number} "

    return _CODE.sub(join, text)


def _says(word: str, sentence: str) -> bool:
    """One word of a fact, allowing for endings ("heat" in "heating") and spelled-out numbers."""
    if word in NUMBER_VALUES or any(ch.isdigit() for ch in word):
        return numbers_in(word) <= numbers_in(sentence)
    return any(w.startswith(word.rstrip("s")) for w in re.findall(r"[a-z]+", sentence.lower()))


def states(fact: str, answer: str, titles: dict[str, str] | None = None) -> bool:
    """Are all the words of a listed fact in one sentence of the answer?

    A fault may be named by its code or by its title in the manual (`titles`, by code).

    Not as one phrase: "between the indoor and outdoor units" does state "outdoor unit". A judge
    model asked to do this failed answers that contained the fact word for word.
    """
    answer = re.sub("printed circuit board", "PCB", _join_codes(answer), flags=re.I)
    wanted = re.findall(r"[a-z]*\d+|[a-z]+", fact.lower())
    if any(all(_says(w, s) for w in wanted) for s in llm.split_sentences(answer)):
        return True
    return bool(titles and fact in titles) and states(titles[fact], answer)


class Gemini:
    """One completion per prompt, cached on disk so an interrupted run resumes for free."""

    def __init__(self, model: str):
        from google import genai

        self.model = model
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self.waits = Counter()
        self._lock = threading.Lock()
        self._next = 0.0
        CACHE.mkdir(parents=True, exist_ok=True)

    def _wait_turn(self) -> None:
        with self._lock:
            start = max(time.monotonic(), self._next)
            self._next = start + SPACING_S
        time.sleep(max(0.0, start - time.monotonic()))

    def __call__(self, prompt: str, as_json: bool = False) -> str | None:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()[:24]
        path = CACHE / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        for attempt in range(12):
            self._wait_turn()
            try:
                config = {"temperature": 0.0, "http_options": {"timeout": 60_000}}
                if as_json:
                    config["response_mime_type"] = "application/json"
                response = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                text = (response.text or "").strip()
                if text:
                    path.write_text(text, encoding="utf-8")
                    return text
            except Exception as exc:
                code = llm._status_code(exc)
                timed_out = "timeout" in type(exc).__name__.lower()
                if code not in RETRY and not timed_out:
                    raise
                with self._lock:
                    self.waits[code or "timeout"] += 1
                if "PerDay" in str(exc):
                    self.waits["daily quota used up"] += 1
                    return None
                asked = re.search(r"retryDelay\W+(\d+)", str(exc))
                delay = int(asked.group(1)) if asked else min(60, 2**attempt)
                time.sleep(delay + random.random() * 2)
        return None


class CachedBackend:
    """Gives the agent the same retrying client the answers use."""

    name = "gemini"

    def __init__(self, model: Gemini):
        self._model = model

    def raw(self, prompt: str) -> str:
        if (text := self._model(prompt)) is None:
            raise ConnectionError("no reply from Gemini")
        return text


def find(method: str, question: str, kb: KnowledgeBase, agent: Agent) -> Plan:
    if method == "agentic":
        return agent.plan(question, backend="gemini")
    if method == "graph":
        found = kb.graph.link(question)
        issues = found.issues or [
            i for part in found.parts for i in kb.graph.issues_fixed_with(part, found.category)
        ]
        issues = [] if found.other_brand else issues[:5]
        chunks = [Chunk(i.text, i.source, section=i.id) for i in issues]
    else:
        chunks = kb.retrieve(question, k=5, mode=method)
    return Plan(
        method, question, "", context=render_context(chunks), issues=[c.section for c in chunks]
    )


def reply_to(plan: Plan, write: Gemini) -> tuple[str | None, str]:
    """(reply, who wrote it)"""
    if plan.reply is not None:
        return " ".join(plan.sentences("gemini")), "rules"
    if not plan.context:
        language = plan.language or llm.detect_text_language(plan.question)
        return phrase("no_context", language), "rules"
    text = write(llm.build_prompt(plan.question, plan.context))
    if text is None:
        return None, "failed"
    if plan.route != "search" and not plan.draft:
        return " ".join(llm.split_sentences(text)), "gemini"  # a baseline: no self-check
    kept = []
    for sentence in llm.split_sentences(text):
        if not plan.accepts(sentence):
            break
        kept.append(sentence)
    if kept:
        return " ".join(kept), "gemini"
    return " ".join(plan.fallback("gemini")), "composed"


def judge_one(row: dict, plan: Plan, reply: str, kb: KnowledgeBase, judge: Gemini) -> dict:
    gold = "\n\n".join(kb.graph.issues[g].text for g in row["gold"]) or "(none: must be refused)"
    titles = {i.code: i.title for g in row["gold"] if (i := kb.graph.issues[g]).code}
    missing = [f for f in row.get("must_include") or [] if not states(f, reply, titles)]
    raw = judge(
        JUDGE.format(
            question=row["question"],
            context=plan.context or "(none)",
            gold=gold,
            answer=reply,
            phrases=json.dumps(missing),
        ),
        as_json=True,
    )
    try:
        verdict = json.loads(raw or "")
        verdict = verdict[0] if isinstance(verdict, list) else verdict
        claims, backed = int(verdict["claims"]), int(verdict["supported"])
        agrees = bool(verdict["agrees"])
    except (ValueError, KeyError, TypeError, IndexError):
        return {"faithful": None, "correct": None, "problem": "judge gave no usable verdict"}
    return {
        "faithful": min(1.0, backed / claims) if claims else None,
        "correct": bool(row["gold"]) and agrees and not missing,
        "agrees": agrees,
        "synonyms": [],
        "missing": missing,
        "problem": str(verdict.get("problem") or ""),
    }


def accept_synonyms(rows: list[dict], methods: dict[str, list[dict]], judge) -> None:
    """Settle the facts code did not find, for every method at once. Changes the results."""
    questions = {row["id"]: row["question"] for row in rows}
    lacking: dict[tuple[str, str], list[dict]] = {}
    for results in methods.values():
        for result in results:
            for fact in result.get("missing") or []:
                lacking.setdefault((result["id"], fact), []).append(result)

    def settle(item) -> None:
        (question, fact), results = item
        replies = sorted({r["reply"] for r in results})
        listed = "\n".join(f"{i}. {reply}" for i, reply in enumerate(replies, 1))
        raw = judge(
            SYNONYMS.format(question=questions[question], fact=fact, replies=listed), as_json=True
        )
        try:
            stating = {replies[int(i) - 1] for i in json.loads(raw or "")["stating"]}
        except (ValueError, KeyError, TypeError, IndexError):
            stating = set()
        for result in results:
            if result["reply"] in stating:
                result["missing"].remove(fact)
                result["synonyms"].append(fact)
                result["correct"] = result["agrees"] and not result["missing"]

    for item in lacking.items():  # one at a time: two facts can share a result
        settle(item)


def evaluate(method, rows, kb, agent, write, judge, lock) -> dict:
    def one(row: dict) -> dict:
        with lock:  # embedding models are not built for concurrent use
            plan = find(method, row["question"], kb, agent)
        reply, author = reply_to(plan, write)
        gold, sections = row["gold"], plan.issues[:5]
        result = {
            "id": row["id"],
            "kind": row["kind"],
            "answerable": bool(gold),
            "author": author,
            "retrieved": sections,
            "reply": reply,
            "recall": len(set(gold) & set(sections)) / len(gold) if gold else None,
        }
        if reply is None:
            return result
        result["refused"] = llm.is_refusal(reply)
        if result["refused"]:
            result |= {"faithful": None, "correct": not gold, "problem": ""}
        elif author == "rules" and plan.route == "clarify":
            result |= {"faithful": None, "correct": False, "problem": "asked which device"}
        else:
            result |= judge_one(row, plan, reply, kb, judge)
        return result

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, rows))
    return {"results": results}


def summarize(results: list[dict]) -> dict:
    def mean(key, keep=lambda r: True):
        values = [r[key] for r in results if r.get(key) is not None and keep(r)]
        return round(statistics.fmean(values), 3) if values else None

    kinds = dict.fromkeys(r["kind"] for r in results if r["answerable"])
    return {
        "n": len(results),
        "written_by": dict(Counter(r["author"] for r in results)),
        "recall_at_5": {k: mean("recall", lambda r, k=k: r["kind"] == k) for k in kinds},
        "correct": {k: mean("correct", lambda r, k=k: r["kind"] == k) for k in kinds}
        | {"all": mean("correct", lambda r: r["answerable"])},
        "faithful": mean("faithful"),
        "faithful_n": sum(r.get("faithful") is not None for r in results),
        "refused_out_of_kb": mean("refused", lambda r: not r["answerable"]),
        "false_refusals": mean("refused", lambda r: r["answerable"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--questions", type=Path, help="JSONL; default: the test split")
    parser.add_argument("--judge", default="gemini-3.1-flash-lite")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", default="test")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    if args.questions:
        lines = args.questions.read_text(encoding="utf-8").splitlines()
        rows = [r for line in lines if line.strip() and (r := json.loads(line))["question"]]
        if not rows:
            print(f"{args.questions} has no questions yet.")
            return 1
    else:
        rows = load_questions(args.split)
    rows = rows[: args.limit]

    write, judge = Gemini(settings.gemini_model), Gemini(args.judge)
    llm.get_llm.cache_clear()
    llm.BACKENDS["gemini"] = lambda: CachedBackend(write)
    kb = KnowledgeBase()
    kb.ingest_directory()
    agent = Agent(kb, Path(tempfile.mkdtemp()) / "tickets.jsonl")
    lock = threading.Lock()
    report = {"answers": write.model, "judge": judge.model, "methods": {}}
    for method in args.methods.split(","):
        report["methods"][method] = evaluate(method, rows, kb, agent, write, judge, lock)
        print(f"{method:8} answered", flush=True)
    methods = report["methods"]
    accept_synonyms(rows, {m: methods[m]["results"] for m in methods}, judge)
    for method, found in methods.items():
        methods[method] = {"summary": summarize(found["results"]), **found}
        print(f"{method:8}", json.dumps(methods[method]["summary"]), flush=True)
    report["retries"] = {"answers": dict(write.waits), "judge": dict(judge.waits)}
    print("retries", report["retries"])
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
