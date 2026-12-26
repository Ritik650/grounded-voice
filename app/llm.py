"""Answer generation, grounded in retrieved context.

Three interchangeable backends behind one interface:

  extractive -- no API key, no network, deterministic. The default, so the pipeline,
                the tests and CI all run out of the box and the eval numbers are
                reproducible on any machine.
  gemini     -- hosted, best quality, adds network RTT to the critical path.
  ollama     -- local model, keeps everything offline.

All three stream. In a voice pipeline that matters more than raw quality: TTS can
start speaking the first sentence while the model is still writing the second, which
removes most of the generation time from time-to-first-audio.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache

from .config import settings
from .language import LANGUAGES, PHRASES, detect_text_language, is_phrase, phrase
from .quantities import numbers_in

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a voice assistant. You are speaking out loud, so:\n"
    "- Answer ONLY from the provided context. Never guess.\n"
    "- When the user describes a symptom, a fault in the context with that symptom is the "
    "answer: name it and say what the manual says to check first.\n"
    "- The context is several numbered passages. When no single passage holds the whole answer, "
    "combine facts from as many as you need, for example to list every fault that names the "
    "same part, or to say what two faults share.\n"
    f"- Be brief: at most {settings.llm_max_words} words, ideally one or two sentences.\n"
    "- Write plain spoken prose. No markdown, no bullet points, no numbered lists, "
    "no emoji, no citation brackets -- all of it gets read aloud literally.\n"
    "- Expand abbreviations and symbols into words a person would say."
)

NO_CONTEXT_REPLY = PHRASES["no_context"]["en"]

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_WORD = re.compile(r"[a-z0-9']+")
_CONTEXT_BLOCK = re.compile(r"^\[(\d+)\]\s*\(([^)]*)\)\s*", re.MULTILINE)

# Deliberately broad. Spoken questions are full of conversational filler ("actually,
# what are your support hours") and every filler word that survives into the term set
# is a chance for an unrelated sentence to look relevant.
STOPWORDS = {
    "a",
    "about",
    "actually",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "get",
    "gets",
    "had",
    "has",
    "have",
    "here",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "many",
    "may",
    "me",
    "might",
    "more",
    "most",
    "much",
    "must",
    "my",
    "need",
    "not",
    "of",
    "on",
    "only",
    "or",
    "our",
    "out",
    "over",
    "per",
    "please",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "very",
    "want",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


@dataclass(frozen=True)
class Turn:
    """One completed exchange, kept only to resolve references in the next question."""

    user: str
    assistant: str


type History = Sequence[Turn]

# Spoken follow-ups are short and referential ("and how much is that one?"), so the
# model needs the previous exchange to know what "that one" is. The framing matters:
# history is for resolving references only. Without that instruction the model treats
# its own earlier answers as source material and will happily re-assert a fact that has
# dropped out of the retrieved context, which is exactly the grounding failure the
# whole retrieval layer exists to prevent.
HISTORY_PREAMBLE = (
    "Earlier turns in this conversation, most recent last. Use them ONLY to work out "
    "what the question refers to (pronouns, 'that one', 'it'). They are not a source "
    "of facts -- every fact in your answer must still come from the Context below."
)


def format_history(history: History | None, max_chars: int = 400) -> str:
    """Render recent turns for the prompt, newest-biased and length-capped."""
    if not history:
        return ""
    lines = []
    for turn in history:
        lines.append(f"User: {_clip(turn.user, max_chars)}")
        lines.append(f"Assistant: {_clip(turn.assistant, max_chars)}")
    return "\n".join(lines)


def build_prompt(question: str, context: str, history: History | None = None) -> str:
    context_block = context.strip() or "(no relevant documents were retrieved)"
    sections = [SYSTEM_PROMPT]
    language = detect_text_language(question)
    # An exact sentence, so that a refusal can be recognised instead of guessed at.
    sections.append(
        "If the context does not contain the answer, reply with exactly this sentence and "
        f"nothing else: {phrase('no_context', language)}"
    )
    if language != "en":
        sections.append(
            f"The user is speaking {LANGUAGES[language].name}. Answer in {LANGUAGES[language].name}, "
            "in its own script, even though the context is in English. Keep model names, part "
            "numbers and error codes exactly as the context writes them."
        )
    if past := format_history(history):
        sections.append(f"{HISTORY_PREAMBLE}\n{past}")
    sections.append(f"Context:\n{context_block}")
    sections.append(f"Question: {question}\nSpoken answer:")
    return "\n\n".join(sections)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."


def is_refusal(reply: str) -> bool:
    return is_phrase("no_context", reply)


class ExtractiveBackend:
    """Ranks context sentences against the question and returns the best ones.

    Not a language model and does not pretend to be one -- it cannot paraphrase or
    combine facts. What it can do is never hallucinate (every word it returns came
    from the KB) and never vary between runs, which is exactly what you want holding
    the default slot in a latency benchmark.
    """

    name = "extractive"

    def stream(self, question: str, context: str, history: History | None = None):
        yield self.complete(question, context, history)

    def complete(self, question: str, context: str, history: History | None = None) -> str:
        if detect_text_language(question) != "en":
            # It can only quote English and match English words. Questions about manuals
            # never get here in this mode: the agent composes those answers itself.
            return phrase("no_context", detect_text_language(question))

        # History is deliberately ignored. Resolving "that one" needs a language
        # model; sentence ranking cannot do it, and splicing the previous question
        # into the term set would just pull in stale keywords and mis-rank.
        if not context.strip():
            return NO_CONTEXT_REPLY

        q_terms = _content_words(question)
        if not q_terms:
            return NO_CONTEXT_REPLY

        scored: list[tuple[float, str]] = []
        for rank, block in enumerate(_context_blocks(context)):
            # Trust the retriever's ordering. Hybrid search already judged which
            # passage answers the question using semantics this backend has no access
            # to; lexical overlap alone happily prefers a keyword-dense sentence from
            # the fourth-ranked chunk over the right one from the first.
            rank_weight = 1.0 / (1.0 + 0.35 * rank)
            for raw in _split_sentences(block):
                sentence = raw.strip()
                # Short fragments are almost always markdown headings, which read as a
                # non-sequitur when spoken ("Late payments. Accounts more than...").
                if len(sentence) < 20:
                    continue
                terms = _content_words(sentence)
                if not terms:
                    continue
                overlap = len(q_terms & terms)
                if overlap:
                    # Normalise by sentence length so a long paragraph doesn't win on
                    # raw term count alone.
                    scored.append((rank_weight * overlap / (len(terms) ** 0.5), sentence))

        if not scored:
            return NO_CONTEXT_REPLY

        scored.sort(key=lambda s: -s[0])
        reply, words = [], 0
        covered: set[str] = set()

        for _score, sentence in scored[:4]:
            terms = _content_words(sentence)
            # A second sentence earns its place only by answering part of the question
            # the first one didn't. Ranking by score alone picks near-duplicates -- for
            # "how much is the gigabit plan" the Starter plan's sentence scores almost
            # as high, and appending it doubled the spoken reply to 12 seconds while
            # adding nothing. Spoken replies pay for every redundant word.
            new_terms = (q_terms & terms) - covered
            if reply and not new_terms:
                continue
            n = len(sentence.split())
            if words + n > settings.llm_max_words and reply:
                break
            reply.append(sentence)
            covered |= q_terms & terms
            words += n
            if len(reply) == 2:
                break
        return " ".join(reply)


class GeminiBackend:
    """Hosted Gemini Flash, streamed token by token.

    Two things matter for a voice loop and neither is the default:

    * **Thinking is off.** Gemini 3.x reasons before answering unless told not to,
      which measured 2390 ms to first token on 3.5-flash versus 850 ms with
      `thinking_budget=0`. For one-sentence answers read straight out of retrieved
      context there is nothing to reason about, so it is pure added silence.
    * **Tokens are yielded as they arrive**, never accumulated. `stream_sentences`
      turns them into whole sentences and TTS starts on the first one, so the rest of
      generation overlaps with speech instead of preceding it.
    """

    name = "gemini"

    def __init__(self):
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "google-genai is not installed. `pip install -r requirements-llm.txt` "
                "or set LLM_BACKEND=extractive."
            ) from exc
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (LLM_BACKEND=gemini).")

        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options={"timeout": settings.gemini_timeout_s * 1000},
        )
        self.model = settings.gemini_model
        self._config = self._build_config()

    def _build_config(self):
        if settings.gemini_thinking_budget < 0:
            return None
        from google.genai import types

        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=settings.gemini_thinking_budget)
        )

    def stream(self, question: str, context: str, history: History | None = None):
        prompt = build_prompt(question, context, history)
        emitted = False
        try:
            for token in self._generate(prompt, self._config):
                emitted = True
                yield token
        except Exception as exc:
            # Not every Flash model accepts a thinking budget -- 3.6-flash and
            # 3.5-flash-lite reject it with a 400. Drop it once, permanently for this
            # process, rather than failing every turn or paying a probe request each
            # time. Only safe before any token was emitted; retrying mid-stream would
            # speak the first half of the answer twice.
            if emitted or self._config is None or not _is_bad_request(exc):
                raise
            log.info(
                "Model %s rejected thinking_budget (%s); retrying without it.",
                self.model,
                _brief(exc),
            )
            self._config = None
            yield from self._generate(prompt, None)

    def _generate(self, prompt: str, config) -> Iterator[str]:
        for event in self._client.models.generate_content_stream(
            model=self.model, contents=prompt, config=config
        ):
            if event.text:
                yield event.text

    def complete(self, question: str, context: str, history: History | None = None) -> str:
        return "".join(self.stream(question, context, history)).strip()

    def raw(self, prompt: str) -> str:
        """One completion of a prompt that is not a grounded question."""
        return "".join(self._generate(prompt, None)).strip()


class OllamaBackend:
    name = "ollama"

    def __init__(self):
        import httpx

        self._client = httpx.Client(base_url=settings.ollama_host, timeout=120.0)

    def stream(self, question: str, context: str, history: History | None = None):
        yield from self._generate(build_prompt(question, context, history))

    def raw(self, prompt: str) -> str:
        return "".join(self._generate(prompt)).strip()

    def _generate(self, prompt: str) -> Iterator[str]:
        import json

        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": 0.2, "num_predict": settings.llm_max_words * 3},
        }
        with self._client.stream("POST", "/api/generate", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("response"):
                    yield chunk["response"]

    def complete(self, question: str, context: str, history: History | None = None) -> str:
        return "".join(self.stream(question, context, history)).strip()


BACKENDS = {
    "extractive": ExtractiveBackend,
    "gemini": GeminiBackend,
    "ollama": OllamaBackend,
}


@cache
def get_llm(backend: str | None = None):
    name = (backend or settings.llm_backend).lower()
    if name not in BACKENDS:
        raise ValueError(f"Unknown LLM backend {name!r}. Options: {sorted(BACKENDS)}")
    try:
        return BACKENDS[name]()
    except Exception as exc:
        if name == "extractive":
            raise
        # A missing key shouldn't take the whole service down mid-conversation --
        # degrade to grounded extraction and say so loudly in the logs.
        log.warning("LLM backend %r unavailable (%s); falling back to extractive.", name, exc)
        return ExtractiveBackend()


@lru_cache(maxsize=1024)
def translate(text: str, language: str, backend: str) -> str | None:
    """`text` in `language` by a language model, or None when that cannot be trusted.

    None when there is no model, when the call fails, and when the numbers and codes on the
    two sides differ. The caller then shows the original: "15 ohms" that becomes "50 ohms"
    in translation is worse than an answer in the wrong language.
    """
    llm = get_llm(backend)
    if not hasattr(llm, "raw"):
        return None
    prompt = (
        f"Translate this text for a repair technician into {LANGUAGES[language].name}. "
        "Reply with the translation only. Keep every instruction and every condition. Keep "
        "error codes, model names and part names exactly as written, in Latin letters. Write "
        f"numbers as digits, exactly as they are in the text.\n\n{text}"
    )
    try:
        translated = " ".join(llm.raw(prompt).split())
    except Exception as exc:
        log.warning("Translation failed (%s); keeping the original.", _brief(exc))
        return None
    if not translated or detect_text_language(translated) != language:
        return None
    if language != "en" and numbers_in(translated) != numbers_in(text):
        log.warning("Translation changed a number or code; keeping the original.")
        return None
    return translated


def answer(
    question: str, context: str, backend: str | None = None, history: History | None = None
) -> str:
    llm = get_llm(backend)
    try:
        return speakable(llm.complete(question, context, history))
    except Exception as exc:
        if isinstance(llm, ExtractiveBackend):
            raise
        log.warning("%s", _fallback_reason(llm, exc))
        return speakable(offline_reply(question, context))


def _iter_tokens(
    llm,
    question: str,
    context: str,
    history: History | None = None,
    fallback: Callable[[], Iterator[str]] | None = None,
) -> Iterator[str]:
    """Token stream with a per-turn safety net.

    Free-tier Gemini has a low requests-per-minute ceiling, so a 429 mid-conversation
    is an expected event, not an exceptional one -- and a voice session that drops its
    WebSocket because the quota ticked over is worse than one that answers slightly
    less fluently. A failed turn degrades to grounded extraction instead.

    The fallback only applies before the first token. Once part of an answer has been
    spoken aloud, substituting a different answer would have the assistant contradict
    itself mid-sentence; better to end the turn and let the user ask again.
    """
    emitted = False
    try:
        for token in llm.stream(question, context, history):
            emitted = True
            yield token
    except Exception as exc:
        if isinstance(llm, ExtractiveBackend):
            raise
        if emitted:
            log.warning("%s -- reply truncated (already speaking)", _fallback_reason(llm, exc))
            return
        log.warning("%s", _fallback_reason(llm, exc))
        yield " ".join(fallback()) if fallback else offline_reply(question, context)


def offline_reply(question: str, context: str) -> str:
    """What to say when the hosted model failed. It is honest about it where the extractive
    backend has nothing to offer, instead of claiming the manual lacks the answer."""
    language = detect_text_language(question)
    if language != "en":
        return phrase("service_busy", language)
    return ExtractiveBackend().complete(question, context)


def stream_sentences(
    question: str,
    context: str,
    backend: str | None = None,
    history: History | None = None,
    fallback: Callable[[], Iterator[str]] | None = None,
) -> Iterator[str]:
    """Regroup the token stream into whole sentences.

    TTS quality collapses if you synthesize token fragments -- prosody is decided per
    utterance, so "The refund" / " window is" / " 30 days" spoken as three clips sounds
    like three unrelated statements. Sentences are the smallest unit that still sounds
    natural, and they arrive fast enough to keep the latency win.
    """
    buffer = ""
    for token in _iter_tokens(get_llm(backend), question, context, history, fallback):
        buffer += token
        while True:
            match = _SENTENCE_END.search(buffer)
            if not match:
                break
            sentence, buffer = buffer[: match.start()], buffer[match.end() :]
            cleaned = speakable(sentence)
            if cleaned:
                yield cleaned
    tail = speakable(buffer)
    if tail:
        yield tail


def split_sentences(text: str) -> list[str]:
    return [s for part in _SENTENCE_END.split(text) if (s := speakable(part))]


def _status_code(exc: Exception) -> int | None:
    """HTTP status from a google-genai / httpx error, whatever shape it arrives in."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


def _is_bad_request(exc: Exception) -> bool:
    return _status_code(exc) == 400 or "INVALID_ARGUMENT" in str(exc)


def _fallback_reason(llm, exc: Exception) -> str:
    """Human-readable log line, naming rate limits explicitly.

    A 429 on the free tier is the single most likely failure in a live voice loop and
    means something the operator can act on (slow down, or add billing), so it should
    not read like a generic crash in the logs.
    """
    code = _status_code(exc)
    if code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
        cause = "rate limited (429) -- free-tier requests-per-minute quota"
    elif code is not None:
        cause = f"HTTP {code}"
    else:
        cause = f"{type(exc).__name__}: {_brief(exc)}"
    return f"LLM backend {llm.name!r} {cause}; falling back to extractive for this turn"


def _brief(exc: Exception, limit: int = 160) -> str:
    text = " ".join(str(exc).split())
    return text[:limit] + ("..." if len(text) > limit else "")


def speakable(text: str) -> str:
    """Strip anything that would be read aloud as punctuation noise."""
    text = re.sub(r"[*_`#]+", "", text)  # markdown emphasis / headings
    text = re.sub(r"\[\d+\]", "", text)  # citation markers
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)  # bullets
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    """Split into sentences, paragraph by paragraph.

    Two failure modes to avoid, and fixing one naively causes the other:

    * Splitting only on `[.!?]` glues markdown headings onto the sentence below them,
      because headings have no terminal punctuation ("Late payments Accounts more
      than 14 days overdue...").
    * Splitting on every newline shreds hard-wrapped prose, which is how markdown is
      normally written. That silently truncated a real answer here at "...500 megabits
      upload for", dropping the price.

    Paragraphs are the right unit: blank lines separate headings from body text, while
    single newlines inside a paragraph are just wrapping and get unwrapped to spaces.
    """
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        unwrapped = " ".join(paragraph.split())
        if unwrapped:
            sentences.extend(_SENTENCE_END.split(unwrapped))
    return sentences


def _context_blocks(context: str) -> list[str]:
    """Split a rendered context back into per-chunk blocks, best-ranked first.

    `KnowledgeBase.context_for` formats each chunk as "[n] (source) text", so the
    retriever's ranking survives into the prompt string. Parsing it back is mildly
    inelegant, but it keeps one `(question, context)` interface across all three
    backends instead of giving the extractive one a privileged structured input.
    """
    matches = list(_CONTEXT_BLOCK.finditer(context))
    if not matches:
        return [context]
    bounds = [m.end() for m in matches] + [len(context)]
    starts = [m.start() for m in matches][1:] + [len(context)]
    return [context[bounds[i] : starts[i]].strip() for i in range(len(matches))]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}
