"""The per-turn agent: decide what a question needs, then do exactly that.

A LangGraph state machine:

    understand -> route -+-> guide     step-by-step repair, position kept per session
                         +-> ticket    create a service ticket
                         +-> confirm   the spoken code sounds like another: ask yes or no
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
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Lock
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .config import settings
from .language import (
    OR,
    detect_text_language,
    device_name,
    fault_name,
    gloss,
    phrase,
    yes_or_no,
)
from .manuals import Issue, ManualGraph, Mentions, _codes, replace_code
from .quantities import NUMBER_VALUES, latin_codes, numbers_in
from .rag import Chunk, KnowledgeBase

log = logging.getLogger(__name__)

_TICKET = re.compile(
    r"\b(create|open|raise|log|make|book|file|register|generate)\b.{0,30}"
    r"\b(ticket|complaint|service (request|call|visit)|technician visit)\b"
)
# "What does error <something> mean?" where <something> is not a code: it was misheard, and
# searching would explain whichever fault happens to be nearest.
_MISHEARD_CODE = re.compile(
    r"\b(error|code)( \S+){1,2} means?\b"
    r"|(एरर|कोड)( \S+){0,2} का (क्या )?(मतलब|अर्थ)"
    r"|(பிழை|குறியீடு|எரர்)( \S+){0,2} (என்றால்|அர்த்தம்|பொருள்)"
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

# Matched on the user's own words, in every language.
NAVIGATION = {
    "next": r"\bnext\b|\bdone\b|\bcontinue\b|\bgo on\b|अगल|आगे|हो गया|அடுத்த|முடிந்தது",
    "repeat": r"\brepeat\b|\bagain\b|दोहरा|फिर से|दोबारा|மீண்டும்|திரும்ப",
    "back": r"\bback\b|\bprevious\b|पिछल|முந்தைய",
    "stop": r"\bstop\b|\bexit\b|\bcancel\b|\bquit\b|बंद कर|रुक|நிறுத்த",
}


@dataclass
class CodeCheck:
    """A spoken question put aside while we ask "do you mean F06, blocked drum?"."""

    question: str
    language: str
    code: str  # as it was heard
    issues: list[Issue]  # the faults it can stand for
    asked: int = 0  # the one we are asking about


@dataclass
class SessionState:
    """What one conversation remembers. Owned by the caller, never shared."""

    focus: Issue | None = None  # the fault being discussed, for "which part is it?"
    step: int | None = None  # 0-based position in focus.steps while guiding
    pending: str | None = None  # a question waiting for "which device?"
    check: CodeCheck | None = None  # a question waiting for "do you mean F06?"

    def clear(self) -> None:
        self.focus = self.step = self.pending = self.check = None


@dataclass
class Plan:
    """The agent's decision. `reply` None means: generate an answer from the chunks.

    A reply is a list of (text, localized) pieces, because a guided step mixes a phrase
    written in the user's language with a step quoted from an English manual.
    """

    route: str
    question: str
    language: str
    reply: list[tuple[str, bool]] | None = None
    chunks: list[Chunk] = field(default_factory=list)
    context: str = ""
    sources: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)  # ids of the manual sections used
    links: list[dict[str, str]] = field(default_factory=list)  # pages of the official manual
    # The answer composed from the manual's own fields, for when a language model that was
    # to write this one fails or strays from the text.
    draft: str | None = None
    # What a screen can show beside the words.
    cited: list[str] = field(default_factory=list)  # ids of the sections the links point to
    step: tuple[int, int] | None = None  # position and total, while guiding
    options: list[str] = field(default_factory=list)  # answers to "which device is it?"

    def accepts(self, sentence: str) -> bool:
        """May this sentence, written by a language model, be spoken?

        A lookup means the graph has already found the answer, so a model that says it is not
        there is wrong: typically the user named a model number the passage does not repeat.
        """
        if self.route == "lookup" and self.draft and llm.is_refusal(sentence):
            return False
        return supported(sentence, self.context)

    def fallback(self, backend: str = "extractive") -> Iterator[str]:
        if self.draft:
            yield from replace(self, reply=[(self.draft, False)]).sentences(backend)
        else:
            yield from llm.split_sentences(llm.offline_reply(self.question, self.context))

    def sentences(self, backend: str = "extractive") -> Iterator[str]:
        """The reply in the user's language, or in the manual's English when no language
        model is there to translate it. Never a guess at a translation."""
        noticed = False
        for text, localized in self.reply or []:
            translated = None
            if not localized and self.language != "en":
                translated = llm.translate(text, self.language, backend)
                if translated is None and not noticed:
                    noticed = True
                    yield from llm.split_sentences(phrase("english_only", self.language))
            yield from llm.split_sentences(translated or text)

    @property
    def text(self) -> str | None:
        return None if self.reply is None else " ".join(self.sentences())


class TurnState(TypedDict, total=False):
    question: str  # as heard
    english: str  # with English keywords, or translated, and rewritten; what the rules read
    language: str
    spoken: bool  # heard, so a code in it may be misheard
    session: SessionState
    history: llm.History
    mentions: Mentions
    route: str
    chunks: list[Chunk]
    attempt: int
    structured: bool
    text: str | list[tuple[str, bool]] | None  # a plain string is English manual text
    localized: bool
    draft: str | None
    sources: list[str]
    used: list[str]
    links: list[dict[str, str]]
    step: tuple[int, int]
    options: list[str]
    backend: str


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
        actions = ("guide", "ticket", "confirm", "clarify", "lookup", "refuse")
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
        backend: str = "extractive",
        attempt: int = 0,
        language: str | None = None,
        spoken: bool = False,
    ) -> Plan:
        """With the extractive backend, search answers are composed from manual fields
        instead of being left to a language model. `attempt` > 0 retrieves more widely."""
        session = session if session is not None else SessionState()
        state = self._app.invoke(
            {
                "question": question,
                "language": language or detect_text_language(question),
                "spoken": spoken,
                "session": session,
                "history": history or [],
                "attempt": attempt,
                "structured": backend == "extractive",
                "backend": backend,
            }
        )
        language = state["language"]
        chunks = state.get("chunks", []) if state["route"] == "search" else []
        reply = state.get("text")
        if isinstance(reply, str):
            reply = [(reply, state.get("localized", False))]
        used = state.get("used") or [c.section for c in chunks if c.section]
        context, draft = render_context(chunks), state.get("draft")
        if state["route"] == "lookup" and backend != "extractive" and used:
            # The graph has found the answer; the model only words it. It sees the composed
            # answer first, because no single section says what several have in common.
            draft, reply = reply[0][0], None
            texts = [draft, *(self.graph.issues[i].text for i in used)]
            context = "\n\n".join(f"[{n}] (manual) {t}" for n, t in enumerate(texts, 1))
        # A composed answer cites the sections it used. A generated one may draw on any
        # passage it was shown, so it cites the best match only.
        cited = used if reply or state["route"] == "lookup" else used[:1]
        return Plan(
            route=state["route"],
            # A follow-up is generated from its rewritten form. Other languages keep the
            # user's words, because the prompt takes the reply language from them.
            question=state["english"] if language == "en" else state["question"],
            language=language,
            reply=reply,
            chunks=chunks,
            context=context,
            draft=draft,
            sources=state.get("sources") or sorted({c.source for c in chunks}),
            issues=used,
            links=state.get("links") or [self.graph.issues[i].link() for i in cited],
            cited=cited,
            step=state.get("step"),
            options=state.get("options", []),
        )

    # -- nodes ----------------------------------------------------------------

    def _understand(self, s: TurnState) -> TurnState:
        resumed = self._answer_to_check(s)
        return {**resumed, **self._read({**s, **resumed})}

    def _answer_to_check(self, s: TurnState) -> TurnState:
        """Take up the question that waited for "do you mean F06?", if this turn settles it."""
        session, check = s["session"], s["session"].check
        if not check:
            return {}
        text = s["question"]
        words, codes = len(text.split()), _codes(gloss(text))
        # A longer sentence asks something new, whatever it begins with.
        answer = yes_or_no(text) if words <= (6 if codes else 4) else None
        asked = check.issues[check.asked]
        # "No, F60" settles it. "No, not F06" does not.
        named = [i for i in check.issues if i.code in codes and (answer is not False or i != asked)]
        chosen = None
        if named and (answer is not None or words <= 3):
            chosen = named[0]
        elif answer:
            chosen = asked
        if chosen:
            session.check = None
            question = replace_code(latin_codes(check.question), check.code, chosen.code)
            return {"question": question, "language": check.language, "spoken": False}
        if answer is False:
            check.asked += 1
        elif not (codes == [check.code] and words <= 3) and not (s["spoken"] and words <= 2):
            # Not just the code, misheard once more, and not a word or two we did not catch.
            session.check = None
            return {}
        return {"language": check.language}

    def _read(self, s: TurnState) -> TurnState:
        session, question = s["session"], s["question"]
        if session.check:  # still waiting: nothing else in this turn matters
            return {"english": question, "mentions": Mentions()}
        english = gloss(question)
        mentions = self.graph.link(english)
        if s["language"] != "en" and not mentions.issues and session.step is None:
            # For searching only. A bad translation here costs a wrong passage, which the
            # checks downstream still see; it is never spoken.
            english = llm.translate(question, "en", s["backend"]) or english
            mentions = self.graph.link(english)

        answers_which_device = mentions.category and not (mentions.issues or mentions.unknown_codes)
        if session.pending and answers_which_device:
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
        if session.check or (s["spoken"] and self._sounds_like_another(s)):
            return {"route": "confirm"}
        if session.step is not None and _navigation(s["question"]):
            return {"route": "guide"}
        unknown = m.unknown_codes and not m.issues
        if _TICKET.search(text) and not unknown:  # else it would be filed for the last fault
            return {"route": "ticket"}
        if m.other_brand or unknown:
            return {"route": "refuse"}
        if m.ambiguous and not _SHARED.search(text):
            return {"route": "clarify"}
        if m.issues:
            wants_steps = _GUIDE.search(text) and m.issues[0].steps
            return {"route": "guide" if wants_steps else "lookup"}
        if m.parts and _WHICH_CODES.search(text):
            return {"route": "lookup"}
        if _MISHEARD_CODE.search(s["question"].lower()):
            return {"route": "clarify"}
        return {"route": "search"}

    def _sounds_like_another(self, s: TurnState) -> bool:
        found = None if s["mentions"].other_brand else self.graph.sound_alikes(s["english"])
        if found:
            s["session"].check = CodeCheck(s["question"], s["language"], *found)
        return bool(found)

    def _confirm(self, s: TurnState) -> TurnState:
        """One fault at a time, yes or no. Never "say it again": it would be misheard again."""
        check, language = s["session"].check, s["language"]
        options = [i.code for i in check.issues]
        if check.asked == len(check.issues):
            s["session"].check = None
            return {"text": phrase("code_unsure", language), "localized": True}
        issue = check.issues[check.asked]
        text = phrase("code_check", language).format(
            code=issue.code, fault=fault_name(issue.code, issue.title, language)
        )
        return {"text": text, "localized": True, "options": options}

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
        return {
            "text": [
                (head, True),
                (issue.steps[session.step], False),
                (phrase("guide_prompt", language), True),
            ],
            "sources": [issue.source],
            "used": [issue.id],
            "links": [issue.link(session.step)],
            "step": (session.step + 1, len(issue.steps)),
        }

    def _ticket(self, s: TurnState) -> TurnState:
        session = s["session"]
        issue = (s["mentions"].issues or [session.focus])[0]
        if issue is None:
            return {"text": phrase("ticket_needs_fault", s["language"]), "localized": True}
        session.focus = issue
        number = self.tickets.create(issue, s["question"], s["language"])
        text = phrase("ticket_created", s["language"]).format(
            number=number, fault=issue.code or issue.title
        )
        return {"text": text, "localized": True, "sources": [issue.source], "used": [issue.id]}

    def _clarify(self, s: TurnState) -> TurnState:
        if not s["mentions"].issues:
            return {"text": phrase("repeat", s["language"]), "localized": True}
        s["session"].pending = s["english"]
        language = s["language"]
        categories = sorted({self.graph.category_of(i) for i in s["mentions"].issues})
        options = [device_name(c, language) for c in categories]
        text = phrase("clarify", language).format(
            code=s["mentions"].issues[0].code, names=OR[language].join(options)
        )
        return {"text": text, "localized": True, "options": options}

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
            # Repair steps need the device to have been named. Similarity alone once answered
            # "how do I fix a cracked phone screen" with the steps for resetting a router.
            named = s["mentions"].category is not None
            if named and issue.steps and _GUIDE.search(s["english"].lower()):
                s["session"].step = 0
                return {**update, **self._guide({**s, "mentions": Mentions()}), "route": "guide"}
            update["text" if s["structured"] else "draft"] = describe(issue, s["english"].lower())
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
        untranslated = detect_text_language(s["english"]) != "en"
        floor = settings.min_similarity_indic if untranslated else settings.min_similarity
        return self.kb.similarity(s["english"]) >= floor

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
    said, known = numbers_in(sentence), numbers_in(context)
    if said - known:
        return False
    if detect_text_language(sentence) != "en":
        return True
    words = {_stem(w) for w in llm._content_words(sentence) if w not in NUMBER_VALUES}
    have = {_stem(w) for w in llm._content_words(context)}
    return not words or len(words & have) / len(words) >= 0.5


def _stem(word: str) -> str:
    return word[:5]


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
