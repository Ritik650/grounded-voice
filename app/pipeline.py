"""Turn orchestration: audio in -> transcript -> grounded answer -> audio out.

Holds the models (they are expensive to construct and safe to share) and the wiring
between stages, so the FastAPI layer stays a transport shim and the eval harness can
drive the exact same code path the server does.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import llm
from .agent import Agent, Plan, SessionState
from .asr import ASR, Transcript, build_asr
from .audio import load_audio
from .config import settings
from .language import is_phrase, phrase
from .manuals import ManualGraph
from .metrics import END_TO_END, FIRST_SOUND, Trace, registry
from .preprocess import preprocess
from .rag import Chunk, KnowledgeBase
from .tts import TTS, AudioFrame

log = logging.getLogger(__name__)

CHECKING_AFTER_S = 0.1
_WORKERS = ThreadPoolExecutor(8, thread_name_prefix="answer")


def log_retrieval(question: str, chunks: list[Chunk], preview_chars: int = 140) -> None:
    """Dump what retrieval actually returned for a query, when DEBUG_RETRIEVAL is set.

    A wrong spoken answer has two very different causes that look identical from the
    outside: the right passage was never retrieved, or it was retrieved and the model
    ignored it. Printing the transcript alongside the ranked chunks and their fusion
    scores separates the two in one glance -- and it starts from the transcript because
    the third possibility is that ASR misheard the question in the first place.

    Scores are Reciprocal Rank Fusion scores, not similarities: useful for comparing
    candidates within one query, meaningless as an absolute threshold across queries.
    """
    if not settings.debug_retrieval:
        return
    lines = [f"[retrieval] transcript: {question!r}"]
    if not chunks:
        lines.append("  (nothing retrieved -- empty knowledge base or empty query)")
    for i, chunk in enumerate(chunks, 1):
        preview = " ".join(chunk.text.split())[:preview_chars]
        lines.append(f"  {i}. rrf={chunk.score:.4f}  {chunk.source}  {preview}")
    log.info("\n".join(lines))


@dataclass
class TurnResult:
    transcript: str
    reply: str
    sources: list[str] = field(default_factory=list)
    audio: np.ndarray | None = None
    sample_rate: int = 22_050
    timings: dict[str, float] = field(default_factory=dict)
    grounded: bool = True
    language: str = "en"
    links: list[dict[str, str]] = field(default_factory=list)  # official manual pages
    route: str = ""  # which branch of the agent answered
    needs_repeat: bool = False  # heard something, but too unsure of it to answer


class VoiceAssistant:
    def __init__(
        self,
        asr: ASR | None = None,
        kb: KnowledgeBase | None = None,
        tts: TTS | None = None,
        llm_backend: str | None = None,
    ):
        self.asr = asr or build_asr()
        self.kb = kb or KnowledgeBase()
        self.tts = tts or TTS()
        self.llm_backend = llm_backend or settings.llm_backend
        self._asr_prompt: str | None = None
        self.agent = Agent(self.kb)

    # -- setup ----------------------------------------------------------------

    def bootstrap(self, ingest: bool = True) -> None:
        """Load the KB and pay every model's first-inference cost up front."""
        if ingest and self.kb.count() == 0:
            self.kb.ingest_directory()
        elif not self.kb.graph.manuals:  # vectors persisted in Qdrant; the graph is not
            self.kb.graph = ManualGraph.from_directory(settings.kb_dir)
        self.refresh_asr_prompt()
        self.warmup()

    def refresh_asr_prompt(self) -> None:
        """Bias ASR toward the KB's proper nouns.

        Grounding starts at recognition: if Whisper writes "Aurora Bank" as "a roar
        of bank", no amount of retrieval quality recovers the turn.
        """
        hint = self.kb.vocabulary_hint()
        self._asr_prompt = f"Terms that may be mentioned: {hint}." if hint else None

    @property
    def asr_prompt(self) -> str | None:
        """Domain vocabulary bias, shared with the streaming partial decoder."""
        return self._asr_prompt

    def warmup(self) -> None:
        # Alongside the rest: it only waits for the network.
        threading.Thread(target=self._warmup_llm, daemon=True).start()
        silence = np.zeros(settings.sample_rate // 2, dtype=np.float32)
        self.asr.transcribe(silence)  # router, plus whichever model it picks
        self.asr.transcribe(silence, language="hi" if "hi" in settings.languages else "en")
        self.tts.warmup()

    def _warmup_llm(self) -> None:
        """Open the TLS connection and settle the thinking-budget question up front.

        A hosted backend otherwise spends the user's first turn on a TLS handshake and,
        for models that reject `thinking_budget`, one rejected request before the retry
        succeeds. Costs a single API call at boot; on the free tier that is one request
        out of the per-minute quota, spent where nobody is waiting.
        """
        if self.llm_backend == "extractive":
            return
        try:
            start = time.perf_counter()
            llm.answer("ping", "", backend=self.llm_backend)
            log.info("LLM warmup (%s) took %.2fs", self.llm_backend, time.perf_counter() - start)
        except Exception as exc:
            # Never block startup on a remote service. Turns fall back to extractive.
            log.warning("LLM warmup failed for %r: %s", self.llm_backend, exc)

    # -- stages ---------------------------------------------------------------

    def transcribe(
        self, audio: np.ndarray, trace: Trace, language: str | None = None
    ) -> Transcript:
        with trace.stage("preprocess"):
            audio = preprocess(audio)
        with trace.stage("asr"):
            return self.asr.transcribe_final(
                audio, initial_prompt=self._asr_prompt, language=language
            )

    def plan(
        self,
        question: str,
        trace: Trace,
        history: llm.History | None = None,
        state: SessionState | None = None,
        attempt: int = 0,
        language: str | None = None,
        spoken: bool = False,
    ) -> Plan:
        """Let the agent decide what this turn needs, retrieval included."""
        with trace.stage("retrieval"):
            plan = self.agent.plan(
                question, state, history, self.llm_backend, attempt, language, spoken
            )
        log_retrieval(question, plan.chunks)
        return plan

    def sentences(
        self,
        plan: Plan,
        trace: Trace,
        history: llm.History | None = None,
        state: SessionState | None = None,
    ) -> Iterator[str]:
        """The reply, sentence by sentence, each checked against its sources first.

        If the very first sentence is unsupported, retrieval gets one wider retry before
        the assistant refuses. Later than that something has already been spoken, so the
        reply simply ends at its last supported sentence.
        """
        if plan.reply is not None:
            yield from plan.sentences(self.llm_backend)
            return
        for attempt in range(2):
            spoken = False
            for sentence in llm.stream_sentences(
                plan.question,
                plan.context,
                backend=self.llm_backend,
                history=history,
                fallback=plan.fallback,
            ):
                trusted = is_phrase("service_busy", sentence) or is_phrase("english_only", sentence)
                if not trusted and not plan.accepts(sentence):
                    log.info("Unsupported sentence dropped: %r", sentence)
                    break
                spoken = True
                yield sentence
            if spoken:
                return
            if plan.draft:
                yield from plan.fallback(self.llm_backend)
                return
            if attempt == 0:
                retry = self.plan(plan.question, trace, history, state, attempt=1)
                if retry.reply is not None:
                    yield from retry.sentences(self.llm_backend)
                    return
                plan.chunks, plan.context, plan.sources = retry.chunks, retry.context, retry.sources
        yield phrase("no_context", plan.language)

    # -- whole turns ----------------------------------------------------------

    def respond(self, audio: np.ndarray, synthesize: bool = True) -> TurnResult:
        """M1: one complete batch turn."""
        trace = Trace(label="batch_turn")
        heard = self.transcribe(audio, trace)
        # An uploaded file has not been through the VAD, so a high no-speech score means
        # silence here. In a live session the VAD has already heard a voice, and the same
        # score means the words were unclear (see Transcript.confident).
        silent = heard.no_speech_prob > settings.asr_max_no_speech
        transcript = "" if silent else heard.text

        if not transcript:
            trace.mark(END_TO_END)
            registry.record(trace)
            return TurnResult(
                transcript="",
                reply="",
                timings=trace.as_dict(),
                sample_rate=self.tts.sample_rate,
            )

        sources: list[str] = []
        links: list[dict[str, str]] = []
        route = "repeat"
        if heard.confident:
            plan = self.plan(transcript, trace, spoken=True)
            with trace.stage("llm"):
                reply = " ".join(self.sentences(plan, trace))
            sources, route, links = plan.sources, plan.route, plan.links
        else:
            reply = phrase("repeat", heard.language)

        speech = None
        if synthesize and reply:
            with trace.stage("tts_total"):
                speech = self.tts.synthesize(reply).astype(np.float32) / 32767.0
        trace.mark(END_TO_END)
        registry.record(trace)

        return TurnResult(
            transcript=transcript,
            reply=reply,
            sources=[] if llm.is_refusal(reply) else sources,
            links=[] if llm.is_refusal(reply) else links,
            audio=speech,
            sample_rate=self.tts.sample_rate,
            timings=trace.as_dict(),
            grounded=bool(sources) and not llm.is_refusal(reply),
            language=heard.language,
            needs_repeat=not heard.confident,
            route=route,
        )

    def respond_file(self, wav_in: str | Path, wav_out: str | Path | None = None) -> TurnResult:
        result = self.respond(load_audio(wav_in))
        if wav_out and result.audio is not None:
            from .audio import write_wav

            write_wav(wav_out, result.audio, result.sample_rate)
        return result

    def stream_reply(
        self,
        question: str,
        trace: Trace | None = None,
        history: llm.History | None = None,
        state: SessionState | None = None,
        language: str | None = None,
        on_plan: Callable[[Plan], None] | None = None,
        spoken: bool = False,
    ) -> Iterator[tuple[str, AudioFrame | None]]:
        """M2: sentence-by-sentence generation, each sentence synthesized as it lands.

        Yields (sentence, frame) pairs -- sentence first with frame=None so the caller
        can display the text immediately, then its audio frames. Frames that come with no
        sentence are the "checking the manual" line. The generator is the
        cancellation point for barge-in: the caller simply stops iterating.

        `history` and `state` belong to the WebSocket session, so memory is per
        connection. `language` overrides the reply language, for turns whose text the user
        did not say (a photo in a Hindi conversation). `on_plan` is told the agent's decision before the first sentence.
        `spoken`: the question was heard, not typed, so a code in it may be misheard.
        """
        trace = trace or Trace(label="stream_turn")
        spoken_in = language or llm.detect_text_language(question)
        timed: dict[str, float] = {}

        def answer() -> Iterator[str]:
            plan = self.plan(question, trace, history, state, language=language, spoken=spoken)
            if on_plan:
                on_plan(plan)
            timed["planned"] = time.perf_counter()
            yield from self.sentences(plan, trace, history, state)

        # For a streaming turn the useful LLM number is time-to-first-sentence, not
        # total generation time: everything after the first sentence overlaps with TTS
        # and playback, so it never reaches the user as latency.
        def llm_time() -> None:
            if "planned" in timed:
                ms = (time.perf_counter() - timed["planned"]) * 1000
                trace.stages.setdefault("llm", ms)

        def next_sentence() -> str | None:
            with llm.turn_started(trace.t0):  # here, as each may run on a different thread
                sentence = next(sentences, None)
            llm_time()
            return sentence

        checked_until = 0.0  # ms into the turn at which the checking line stops playing
        try:
            sentences = answer()
            checking = self.tts.checking.get(spoken_in) if hasattr(self.tts, "checking") else None
            if checking:
                # The answer is worked out on another thread. If it needs a hosted model it is
                # not here within a moment, and a cached line fills the wait. Replies made by
                # rule arrive at once and are not held up by it.
                first = _WORKERS.submit(next_sentence)
                if not wait([first], CHECKING_AFTER_S).done:
                    checked_until = trace.mark(FIRST_SOUND)
                    for frame in checking:
                        checked_until += frame.duration_s * 1000
                        yield None, frame
                sentence = first.result()
            else:
                sentence = next_sentence()
            while sentence is not None:
                yield sentence, None
                with trace.stage("tts_total"):
                    for frame in self.tts.stream(sentence):
                        trace.mark("tts_first_chunk")
                        trace.mark(FIRST_SOUND)
                        trace.mark(END_TO_END, at_least=checked_until)
                        yield sentence, frame
                sentence = next_sentence()
        finally:
            llm_time()
            registry.record(trace)

    def stream_phrase(
        self, key: str, language: str, trace: Trace
    ) -> Iterator[tuple[str, AudioFrame | None]]:
        """Speak a fixed phrase, in the same (sentence, frame) shape as `stream_reply`."""
        text = phrase(key, language)
        yield text, None
        with trace.stage("tts_total"):
            for frame in self.tts.stream(text):
                trace.mark("tts_first_chunk")
                trace.mark(FIRST_SOUND)
                trace.mark(END_TO_END)
                yield text, frame
        registry.record(trace)


@lru_cache(maxsize=1)
def get_assistant() -> VoiceAssistant:
    return VoiceAssistant()


def run(wav_in: str, wav_out: str) -> dict:
    """Plan-compatible one-shot entry point."""
    result = get_assistant().respond_file(wav_in, wav_out)
    return {
        "transcript": result.transcript,
        "reply": result.reply,
        "audio": str(wav_out),
        "sources": result.sources,
        "timings": result.timings,
    }
