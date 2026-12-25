"""The per-turn agent: decide what a question needs, then do exactly that.

A LangGraph state machine:

    understand -> route -+-> guide     step-by-step repair, position kept per session
                         +-> ticket    create a service ticket
                         +-> clarify   the question fits two devices: ask which one
                         +-> lookup    answer by traversing the manual graph
                         +-> refuse    names a brand or code no manual covers
                         +-> search -> grade -+-> (generate)
                               ^              +-> refuse
                               +--- widen ----+

Routing is rules, not an LLM call. Every branch is triggered by something concrete (a
fault code, a part name, "next"), rules cost under a millisecond on a path where users
hear every 100 ms, and the assistant keeps working offline. The language model, when one
is configured, is used where language is the problem: writing the answer and resolving
follow-ups the rules cannot.

Free-text answers are generated outside the graph so they can be streamed, and each
sentence is checked against the retrieved text before it is spoken (`supported`).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .config import settings
from .language import detect_text_language, phrase
from .manuals import Issue, ManualGraph, Mentions
from .rag import Chunk, KnowledgeBase

log = logging.getLogger(__name__)

_TICKET = re.compile(
    r"\b(create|open|raise|log|make|book|file|register|generate)\b.{0,30}"
    r"\b(ticket|complaint|service (request|call|visit)|technician visit)\b"
)
_GUIDE = re.compile(
    r"\b(walk me|guide me|step[- ]by[- ]step|steps?|troubleshoot|(help|how)\b.{0,25}\b"
    r"(fix|repair|solve|resolve)|fix (it|this|that))\b"
)
_PART = re.compile(r"\b(parts?|spares?|order|buy|replace(ment)?)\b")
_CAUSE = re.compile(r"\b(why|causes?|caused|reasons?)\b")
_WHICH_CODES = re.compile(r"\b(which|what|list|all|other)\b.{0,25}\b(codes?|errors?|faults?)\b")
_SHARED = re.compile(r"\b(both|common|share[ds]?|same)\b")
_REFERS_BACK = re.compile(r"\b(it|that|this|they|them|those|one|same)\b")

# Matched on the user's own words: these are too short to survive translation reliably.
NAVIGATION = {
    "next": r"\bnext\b|\bdone\b|\bcontinue\b|\bgo on\b|अगल|आगे|हो गया|அடுத்த|முடிந்தது",
    "repeat": r"\brepeat\b|\bagain\b|दोहरा|फिर से|दोबारा|மீண்டும்|திரும்ப",
    "back": r"\bback\b|\bprevious\b|पिछल|முந்தைய",
    "stop": r"\bstop\b|\bexit\b|\bcancel\b|\bquit\b|बंद कर|रुक|நிறுத்த",
}


@dataclass
class SessionState:
    """What one conversation remembers. Owned by the caller, never shared."""

    focus: Issue | None = None  # the fault being discussed, for "which part is it?"
    step: int | None = None  # 0-based position in focus.steps while guiding
    pending: str | None = None  # a question waiting for "which device?"

    def clear(self) -> None:
        self.focus = self.step = self.pending = None


@dataclass
class Plan:
    """The agent's decision. `reply` None means: generate an answer from the chunks."""

    route: str
    question: str
    language: str
    reply: str | None = None
    localized: bool = False  # `reply` is already in `language` rather than English
    chunks: list[Chunk] = field(default_factory=list)
    context: str = ""
    sources: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)  # ids of the manual sections used

    def sentences(self) -> Iterator[str]:
        """The reply, translated one sentence at a time.

        Lazily, so the first sentence is being spoken while the second is translated:
        translation costs over a second per sentence on a CPU.
        """
        for sentence in llm.split_sentences(self.reply or ""):
            yield sentence if self.localized else localize(sentence, self.language)

    @property
    def text(self) -> str | None:
        return None if self.reply is None else " ".join(self.sentences())


class TurnState(TypedDict, total=False):
    question: str  # as heard
    english: str  # translated and rewritten; what the rules read
    language: str
    session: SessionState
    history: llm.History
    mentions: Mentions
    route: str
    chunks: list[Chunk]
    attempt: int
    structured: bool
    text: str | None  # English unless `localized`
    localized: bool
    sources: list[str]
    used: list[str]


class Agent:
    def __init__(self, kb: KnowledgeBase, tickets_path: Path | None = None):
        self.kb = kb
        self.tickets = TicketStore(tickets_path or settings.tickets_path)
        self._app = self._build()

    @property
    def graph(self) -> ManualGraph:
        return self.kb.graph

    def _build(self):
        g = StateGraph(TurnState)
        actions = ("guide", "ticket", "clarify", "lookup", "refuse")
        for name in ("understand", "route", "search", "widen", *actions):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "understand")
        g.add_edge("understand", "route")
        g.add_conditional_edges("route", lambda s: s["route"], [*actions, "search"])
        g.add_conditional_edges("search", self._grade, ["widen", "refuse", END])
        g.add_edge("widen", "search")
        for name in actions:
            g.add_edge(name, END)
        return g.compile()

    def plan(
        self,
        question: str,
        session: SessionState | None = None,
        history: llm.History | None = None,
        structured: bool = True,
        attempt: int = 0,
        language: str | None = None,
    ) -> Plan:
        """`structured`: compose search answers from manual fields instead of leaving them
        to a language model. `attempt` > 0 retrieves more widely."""
        session = session if session is not None else SessionState()
        state = self._app.invoke(
            {
                "question": question,
                "language": language or detect_text_language(question),
                "session": session,
                "history": history or [],
                "attempt": attempt,
                "structured": structured,
            }
        )
        language = state["language"]
        chunks = state.get("chunks", []) if state["route"] == "search" else []
        return Plan(
            route=state["route"],
            # A follow-up is generated from its rewritten form. Other languages keep the
            # user's words, because the prompt takes the reply language from them.
            question=state["english"] if language == "en" else question,
            language=language,
            reply=state.get("text"),
            localized=state.get("localized", False),
            chunks=chunks,
            context=render_context(chunks),
            sources=state.get("sources") or sorted({c.source for c in chunks}),
            issues=state.get("used") or [c.section for c in chunks if c.section],
        )

    # -- nodes ----------------------------------------------------------------

    def _understand(self, s: TurnState) -> TurnState:
        session, question = s["session"], s["question"]
        english = to_english(question, detect_text_language(question))
        mentions = self.graph.link(english)

        if session.pending and mentions.category and not mentions.issues:
            # "Which device?" -> "the washing machine": resume the parked question.
            english = f"{session.pending} ({mentions.category})"
            mentions = self.graph.link(english)
            session.pending = None

        named = mentions.issues or mentions.unknown_codes or mentions.parts
        if session.focus and not named and not mentions.other_brand:
            same_device = mentions.category in (None, self.graph.category_of(session.focus))
            if same_device and self._is_follow_up(english):
                english = f"{english} ({session.focus.device}, {session.focus.spoken_name})"
                mentions.issues = [session.focus]
        elif not self.graph.manuals and s["history"] and _REFERS_BACK.search(english.lower()):
            english = f"{english} ({s['history'][-1].user})"
        return {"english": english, "mentions": mentions}

    @staticmethod
    def _is_follow_up(english: str) -> bool:
        text = english.lower()
        short = len(text.split()) <= 5 and (_PART.search(text) or _CAUSE.search(text))
        return bool(short or _REFERS_BACK.search(text) or _GUIDE.search(text))

    def _route(self, s: TurnState) -> TurnState:
        session, text, m = s["session"], s["english"].lower(), s["mentions"]
        if session.step is not None and _navigation(s["question"]):
            return {"route": "guide"}
        if _TICKET.search(text):
            return {"route": "ticket"}
        if m.other_brand or (m.unknown_codes and not m.issues):
            return {"route": "refuse"}
        if m.ambiguous and not _SHARED.search(text):
            return {"route": "clarify"}
        if m.issues:
            return {"route": "guide" if _GUIDE.search(text) else "lookup"}
        if m.parts and _WHICH_CODES.search(text):
            return {"route": "lookup"}
        return {"route": "search"}

    def _guide(self, s: TurnState) -> TurnState:
        session, language = s["session"], s["language"]
        move = _navigation(s["question"]) if session.step is not None else None
        if s["mentions"].issues and move is None:
            session.focus, session.step = s["mentions"].issues[0], 0
        issue = session.focus
        if move == "stop":
            session.step = None
            return {"text": phrase("guide_stopped", language), "localized": True}
        session.step += {"next": 1, "back": -1}.get(move, 0)
        session.step = max(session.step, 0)
        if session.step >= len(issue.steps):
            session.step = None
            return {"text": phrase("guide_done", language), "localized": True}
        head = phrase("guide_step", language).format(n=session.step + 1, total=len(issue.steps))
        body = localize(issue.steps[session.step], language)
        text = f"{head} {body} {phrase('guide_prompt', language)}"
        return {"text": text, "localized": True, "sources": [issue.source], "used": [issue.id]}

    def _ticket(self, s: TurnState) -> TurnState:
        session = s["session"]
        issue = (s["mentions"].issues or [session.focus])[0]
        if issue is None:
            return {"text": phrase("ticket_needs_fault", s["language"]), "localized": True}
        session.focus = issue
        number = self.tickets.create(issue, s["question"], s["language"])
        text = phrase("ticket_created", s["language"]).format(
            number=number, fault=issue.code or localize(issue.title, s["language"])
        )
        return {"text": text, "localized": True, "sources": [issue.source], "used": [issue.id]}

    def _clarify(self, s: TurnState) -> TurnState:
        s["session"].pending = s["english"]
        names = sorted({self.graph.category_of(i) for i in s["mentions"].issues})
        code = s["mentions"].issues[0].code
        return {
            "text": f"{code} exists on more than one device. Is it the {' or the '.join(names)}?"
        }

    def _lookup(self, s: TurnState) -> TurnState:
        text, m = s["english"].lower(), s["mentions"]
        if m.parts and not m.issues:
            part = m.parts[0]
            issues = self.graph.issues_fixed_with(part, m.category)
            if not issues:
                return {"text": phrase("no_context", s["language"]), "localized": True}
            names = _join([i.spoken_name for i in issues])
            name = next(p for i in issues for p in i.parts if p.lower() == part)
            reply = f"The {_lower(name)} can be the fix for {names}."
            return {
                "text": reply,
                "sources": sorted({i.source for i in issues}),
                "used": [i.id for i in issues],
            }

        if len(m.issues) > 1:
            return self._compare(text, m.issues)
        issue = m.issues[0]
        s["session"].focus, s["session"].step = issue, None
        return {"text": describe(issue, text), "sources": [issue.source], "used": [issue.id]}

    def _compare(self, text: str, issues: list[Issue]) -> TurnState:
        names = _join([i.code or i.title for i in issues])
        sources = sorted({i.source for i in issues})
        shared = self.graph.shared_parts(issues)
        if _SHARED.search(text) or _PART.search(text):
            if shared:
                reply = f"{names} can both be fixed with the {_join([_lower(p) for p in shared])}."
            else:
                reply = f"{names} have no part in common."
        else:
            reply = " ".join(f"{i.spoken_name}. {i.meaning}" for i in issues)
        return {"text": reply, "sources": sources, "used": [i.id for i in issues]}

    def _refuse(self, s: TurnState) -> TurnState:
        return {"text": phrase("no_context", s["language"]), "localized": True, "route": "refuse"}

    def _search(self, s: TurnState) -> TurnState:
        k = settings.retrieval_top_k * (1 + s["attempt"])
        chunks = self.kb.retrieve(s["english"], k=k)
        if s["mentions"].category and self.graph.manuals:
            wanted = {m.source for m in self.graph.manuals if m.category == s["mentions"].category}
            chunks = [c for c in chunks if c.source in wanted]
        issue = self.graph.issues.get(chunks[0].section) if chunks else None
        update: TurnState = {"chunks": chunks}
        if issue and self._relevant(s, chunks):
            s["session"].focus, s["session"].step = issue, None
            if _GUIDE.search(s["english"].lower()):
                s["session"].step = 0
                return {**update, **self._guide({**s, "mentions": Mentions()}), "route": "guide"}
            if s["structured"]:
                update["text"] = describe(issue, s["english"].lower())
        return update

    def _relevant(self, s: TurnState, chunks: list[Chunk]) -> bool:
        """Close enough to answer from?

        The similarity floor guards answers composed directly from a manual section, which
        have no other way to say no. Generated answers do: the backend can refuse, and
        every sentence is checked. The floor was calibrated on fault descriptions and would
        wrongly turn away short questions about other documents.
        """
        if not chunks or not (s["structured"] and chunks[0].section):
            return bool(chunks)
        return self.kb.similarity(s["english"]) >= settings.min_similarity

    def _grade(self, s: TurnState) -> str:
        if s["route"] != "search" or s.get("text") or self._relevant(s, s["chunks"]):
            return END
        if s["attempt"] == 0 and not s["chunks"] and self.kb.count():
            return "widen"
        return "refuse"

    def _widen(self, s: TurnState) -> TurnState:
        return {"attempt": s["attempt"] + 1}


class TicketStore:
    """Service tickets as JSON lines. Stands in for a real ticketing API."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = Lock()

    def create(self, issue: Issue, request: str, language: str) -> int:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            number = 1
            if self.path.exists():
                number += sum(1 for _ in self.path.open(encoding="utf-8"))
            ticket = {
                "number": number,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "device": issue.device,
                "code": issue.code,
                "fault": issue.title,
                "likely_parts": issue.parts,
                "request": request,
                "language": language,
            }
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return number


def describe(issue: Issue, text: str) -> str:
    """Answer about one fault, composed from its manual fields."""
    name = issue.spoken_name
    if _PART.search(text):
        if not issue.parts:
            return f"{name}: the manual does not call for a replacement part."
        parts = [_lower(p) for p in issue.parts]
        if len(parts) == 1:
            return f"For {name}, the part to order is the {parts[0]}."
        return (
            f"For {name}, the part is the {_join(parts, 'or')}, "
            "depending on which check fails. Ask me for the steps to find out."
        )
    if _CAUSE.search(text) and issue.causes:
        return f"{name} can be caused by: {_join([_lower(c) for c in issue.causes[:4]], 'or')}."
    lead = f"{name}. " if issue.code else ""
    first = f" First, {issue.steps[0][0].lower()}{issue.steps[0][1:]}" if issue.steps else ""
    return f"{lead}{issue.meaning}{first}"


def supported(sentence: str, context: str) -> bool:
    """Is this generated sentence backed by the retrieved text?

    Numbers and codes must all appear in the context: they are what a technician acts on
    and what a model most plausibly gets wrong. For English, half of the content words
    must appear too. Other scripts cannot be compared word for word with English context,
    so only the first test applies to them.
    """
    if llm.is_refusal(sentence):
        return True
    said, known = _numbers(sentence), _numbers(context)
    if said - known:
        return False
    if detect_text_language(sentence) != "en":
        return True
    words = {_stem(w) for w in llm._content_words(sentence) if w not in _NUMBER_VALUES}
    have = {_stem(w) for w in llm._content_words(context)}
    return not words or len(words & have) / len(words) >= 0.5


_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_NUMBER_VALUES = {w: i for i, w in enumerate(_UNITS)} | {
    w: 10 * i for i, w in enumerate(_TENS, start=2)
}


def _numbers(text: str) -> set[str]:
    """Codes and numbers, with spelled-out numbers as digits.

    The prompt asks for speakable prose, so a correct answer says "sixty ohms" where the
    manual says "60 ohms". "One" is skipped: it is a pronoun more often than a quantity.
    """
    found = {t.lower() for t in re.findall(r"[A-Za-z]*\d+", text)}
    run: list[str] = []
    # The trailing "" closes a run that reaches the end of the text.
    for word in [*re.findall(r"[a-z]+|[^\sa-z-]", text.lower()), ""]:
        if word in _NUMBER_VALUES or word in _SCALES or (word == "and" and run):
            run.append(word)
            continue
        while run and run[-1] == "and":
            run.pop()
        if run and run != ["one"]:
            found |= {str(value) for value in _spoken_values(run)}
        run = []
    return found


_SCALES = {"hundred": 100, "thousand": 1000}


def _spoken_values(words: list[str]) -> list[int]:
    """["five", "hundred", "and", "ten"] -> [510]; ["fifteen", "and", "sixty"] -> [15, 60]."""
    values, total, current, scaled = [], 0, None, False
    for word in words:
        if word in _SCALES:
            total, current, scaled = total + (current or 1) * _SCALES[word], None, True
        elif word != "and":
            value = _NUMBER_VALUES[word]
            if current is None:
                current = value
            elif current >= 20 and current % 10 == 0 and value < 10:
                current += value
            else:  # a second number, not a continuation of the first
                values.append(total + current)
                total, current, scaled = 0, value, False
    if current is not None or scaled:
        values.append(total + (current or 0))
    return values


def _stem(word: str) -> str:
    return word[:5]


def to_english(text: str, language: str) -> str:
    if language == "en":
        return text
    from .translate import translate

    return translate(text, language, "en")


def localize(text: str, language: str) -> str:
    """Sentence by sentence: NLLB drops clauses when given a paragraph."""
    if language == "en":
        return text
    from .translate import translate

    return " ".join(translate(s, "en", language) for s in llm._SENTENCE_END.split(text) if s)


def render_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, c in enumerate(chunks))


def _navigation(text: str) -> str | None:
    if len(text.split()) > 6:  # "what happens next if the pump is fine" is a question
        return None
    return next((k for k, p in NAVIGATION.items() if re.search(p, text.lower())), None)


def _lower(text: str) -> str:
    """Lowercase, except acronyms: "Indoor control PCB" -> "indoor control PCB"."""
    return " ".join(w if w.isupper() else w.lower() for w in text.split())


def _join(items: list[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"
