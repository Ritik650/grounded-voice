"""FastAPI transport layer: batch /chat (M1) and streaming /ws (M2).

## WebSocket protocol

Client -> server
  binary                      raw PCM16LE mono @ `sample_rate` (see the `ready` message)
  {"type": "flush"}           end of input; force-close any in-flight utterance
  {"type": "image", "data"}   base64 photo of a display or label, answered like a question
  {"type": "text", "text"}    a typed or tapped question, answered like a spoken one. Optional
                              "language", for taps such as "next" that have no script of
                              their own to tell it by
  {"type": "hush"}            stop speaking, but remember the conversation
  {"type": "reset"}           stop speaking and forget the conversation

Server -> client
  {"type": "warming"}         the models are still loading; "ready" follows
  {"type": "ready", ...}      handshake: sample rates, model names, devices with a manual, and
                              "hosted" when questions are sent to Sarvam and Google
  {"type": "vad", "state": "speech_start" | "speech_end"}
  {"type": "partial", "text"} provisional transcript; may be rewritten
  {"type": "final", "text", "language", "confident"}
                              endpointed transcript; this is what drives the answer.
                              When not confident, the reply asks the user to repeat
  {"type": "photo", "seen"}   what was read from the photo
  {"type": "reply", "text"}   one per sentence; the first also has "sources", "route",
                              "links" to pages of the official manual, and for the screen:
                              "faults" cited, "step" as [position, total] while guiding,
                              "options" when it asks which device or fault code is meant
  {"type": "audio_start", "sample_rate"}   binary frames follow, at *this* rate
  binary                      PCM16LE mono TTS audio. In Hindi and Tamil a short "checking the
                              manual" may come before the first "reply"
  {"type": "audio_end"}
  {"type": "interrupt"}       barge-in: stop playback and discard buffered audio
  {"type": "timings", ...}    per-stage latency for the turn just completed

## Concurrency

Receiving and responding are separate tasks. That is the whole point: if the socket
loop blocked while a reply was being spoken, the server would be deaf for exactly the
window in which the user is most likely to interrupt. Model calls are blocking C
extensions, so they run in the executor; the response thread checks a cancel flag
between audio frames, which bounds barge-in reaction time to one frame (~200 ms).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .agent import SessionState
from .asr import StreamingTranscriber, Transcript
from .audio import load_audio, pcm16_to_float32, wav_bytes
from .config import ROOT, settings
from .language import detect_text_language
from .limits import QuestionLimit, visitor_address
from .llm import Turn, is_refusal
from .metrics import Trace, format_table, registry
from .pipeline import VoiceAssistant, get_assistant
from .vad import EventType, UtteranceSegmenter
from .vision import read_photo

log = logging.getLogger(__name__)
FRONTEND_DIR = ROOT / "frontend"
SHORT_ANSWER_S = 2.0  # "हाँ" or "नहीं, दूसरा"; a new question takes longer to say
MAX_TEXT_CHARS = 400  # a typed question; anything longer is not one


def configure_app_logging() -> None:
    """Make the app package's own log records visible under uvicorn.

    Uvicorn configures the `uvicorn.*` loggers and nothing else, so records from
    `app.*` propagate to a root logger with no handler and are dropped by the
    lastResort handler, which only passes WARNING and above. Everything this project
    logs at INFO -- DEBUG_RETRIEVAL dumps, warmup timings, the LLM fallback notices --
    therefore vanished in exactly the deployment where they are wanted.
    """
    app_log = logging.getLogger(__package__ or "app")
    if app_log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
    app_log.addHandler(handler)
    app_log.setLevel(logging.INFO)
    app_log.propagate = False


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    configure_app_logging()
    app.state.ready = asyncio.Event()
    app.state.limit = QuestionLimit(
        settings.questions_per_visitor, settings.questions_per_day, settings.question_counts_path
    )

    def load() -> VoiceAssistant:
        assistant = get_assistant()
        assistant.bootstrap()
        return assistant

    async def load_in_background() -> None:
        # The page is served meanwhile, so a visitor who wakes a sleeping server sees it
        # warming up and not a blank tab.
        try:
            assistant = await asyncio.to_thread(load)
        except Exception:
            # A server that can never answer should be restarted, not left looking alive.
            log.exception("The assistant failed to load; shutting down")
            os.kill(os.getpid(), signal.SIGTERM)
            return
        log.info("Assistant ready (kb chunks=%d)", assistant.kb.count())
        app.state.ready.set()

    loading = asyncio.create_task(load_in_background())
    yield
    loading.cancel()


app = FastAPI(title="Real-Time Voice Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    if not app.state.ready.is_set():
        return JSONResponse({"status": "warming"}, status_code=503)
    assistant = get_assistant()
    return {
        "status": "ok",
        "asr_model": assistant.asr.model_size,
        "tts_engine": assistant.tts.engine.name,
        "llm_backend": assistant.llm_backend,
        "kb_chunks": assistant.kb.count(),
    }


@app.get("/metrics")
async def metrics(format: str = "json"):
    summary = registry.summary()
    if format == "markdown":
        return Response(format_table(summary), media_type="text/markdown")
    return {"turns": registry.turns, "stages": summary}


@app.post("/chat")
async def chat(file: UploadFile = File(...)):
    """M1: upload spoken audio, get transcript + grounded reply + spoken answer."""
    if settings.hosted_only:  # it would bypass the question limits
        raise HTTPException(404, "Not part of the public demo. Use the page.")
    if not app.state.ready.is_set():
        raise HTTPException(503, "Still loading the models.")
    suffix = Path(file.filename or "upload.wav").suffix or ".wav"
    tmp = ROOT / "data" / "tmp" / f"upload{suffix}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(await file.read())

    try:
        audio = await asyncio.to_thread(load_audio, tmp)
    except Exception as exc:
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)

    result = await asyncio.to_thread(get_assistant().respond, audio)
    if not result.transcript:
        return JSONResponse(
            {"transcript": "", "reply": "", "error": "no speech detected"}, status_code=422
        )

    payload = {
        "transcript": result.transcript,
        "reply": result.reply,
        "sources": result.sources,
        "links": result.links,
        "grounded": result.grounded,
        "language": result.language,
        "needs_repeat": result.needs_repeat,
        "route": result.route,
        "timings_ms": result.timings,
        "sample_rate": result.sample_rate,
    }
    if result.audio is not None:
        wav = wav_bytes(result.audio, result.sample_rate)
        payload["audio_wav_base64"] = base64.b64encode(wav).decode("ascii")
    return payload


@app.post("/chat/wav")
async def chat_wav(file: UploadFile = File(...)):
    """Same turn, but returns the spoken reply as a plain WAV (easy to curl)."""
    response = await chat(file)
    if isinstance(response, JSONResponse):
        return response
    audio_b64 = response.get("audio_wav_base64")
    if not audio_b64:
        raise HTTPException(500, "No audio was synthesized")
    return Response(
        base64.b64decode(audio_b64),
        media_type="audio/wav",
        headers={
            # Header values are Latin-1 only, so Hindi and Tamil are percent-encoded.
            "X-Transcript": quote(response["transcript"], safe=" ,.?!'"),
            "X-Reply": quote(response["reply"], safe=" ,.?!'"),
        },
    )


# --------------------------------------------------------------------------------
# Streaming session
# --------------------------------------------------------------------------------


class Session:
    """One WebSocket conversation."""

    def __init__(
        self,
        ws: WebSocket,
        assistant: VoiceAssistant,
        limit: QuestionLimit | None = None,
        visitor: str = "",
    ):
        self.ws = ws
        self.limit = limit or QuestionLimit(0, 0, settings.question_counts_path)
        self.visitor = visitor
        self.last_active = time.monotonic()  # last question, or start of one
        self.assistant = assistant
        self.segmenter = UtteranceSegmenter()
        self.partials = StreamingTranscriber(assistant.asr, initial_prompt=assistant.asr_prompt)

        # Conversation memory lives on the session, never at module scope: two callers
        # sharing one process must not see each other's turns. A bounded deque also
        # means a long conversation cannot grow the prompt without limit.
        self.history: deque[Turn] = deque(maxlen=max(0, settings.conversation_memory_turns))
        self.state = SessionState()  # fault in focus, current step of a guided repair

        self._send_lock = asyncio.Lock()  # one writer at a time on the socket
        self._asr_lock = asyncio.Lock()  # the Whisper model is not re-entrant
        self._partial_running = False
        # Rolling cost of a partial decode on *this* machine. Partials are a nicety;
        # the final transcript is the product. On hardware where a partial cannot
        # finish inside the end-of-utterance hangover, starting one guarantees the
        # answer queues behind it -- measured at 856 ms of added dead air in a
        # CPU-limited container. So the machine's own speed decides whether partials
        # are affordable, rather than a constant tuned on a fast laptop.
        self._partial_ms = 0.0
        # Recognition started during the closing pause, before the endpoint is certain.
        self._routed: asyncio.Task | None = None  # language of the utterance in progress
        self._early: tuple[int, asyncio.Task] | None = None  # (speech_frames, transcript)
        self._response: asyncio.Task | None = None
        self._cancel = threading.Event()  # read by the response thread between frames

        # Playback bookkeeping. TTS runs ~8x faster than real time, so the server
        # finishes *sending* a reply long before the user finishes *hearing* it.
        # Cancelling the generator is therefore not enough to implement barge-in:
        # most interruptions arrive when there is nothing left to cancel and several
        # seconds of audio are still queued in the browser. Tracking how much audio
        # was sent, and when, tells us whether the client is probably still playing.
        self._playback_started: float | None = None
        self._audio_sent_s = 0.0

        self._sources: list[str] = []
        self._route = ""
        self._links: list[dict[str, str]] = []  # pages of the official manual
        self._screen: dict = {}  # what the page shows beside the words
        self.language = "en"  # last language spoken; a photo has none of its own

    # -- messaging ------------------------------------------------------------

    async def send_json(self, payload: dict) -> None:
        async with self._send_lock:
            await self.ws.send_json(payload)

    async def send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    # -- input ----------------------------------------------------------------

    async def _may_ask(self) -> bool:
        """Count a question against the limits, or tell the visitor there are none left."""
        self.last_active = time.monotonic()
        refusal = await asyncio.to_thread(self.limit.spend, self.visitor)
        if refusal:
            await self.send_json({"type": "error", "message": refusal})
        return refusal is None

    async def on_audio(self, raw: bytes) -> None:
        samples = pcm16_to_float32(raw)
        events = self.segmenter.push(samples)

        if self.segmenter.in_speech:
            self.partials.set_audio(self.segmenter.current_audio)

        for event in events:
            if event.type is EventType.SPEECH_START:
                self.last_active = time.monotonic()
                await self.send_json({"type": "vad", "state": "speech_start"})
                await self.barge_in()
            elif event.type is EventType.UTTERANCE:
                await self.send_json({"type": "vad", "state": "speech_end"})
                await self.on_utterance(event.audio, event.speech_frames)

        self._start_early()

        # Never start a partial once the user has stopped making sound. Partials and
        # the final transcript share one Whisper model, so a partial launched into the
        # end-of-utterance pause is still decoding when the endpoint fires, and the
        # answer waits behind it. Measured cost of getting this wrong: ~250 ms of dead
        # air on every turn. Starting them only during active speech means any partial
        # in flight has the whole 600 ms hangover to finish in.
        if (
            self.segmenter.in_speech
            and not self.segmenter.in_hangover
            and not self._partial_running
            and self._partial_ms <= self._partial_budget_ms
            and self._heard_locally
        ):
            # Set the guard here, not inside the task: audio frames arrive faster than
            # the loop schedules tasks, so a flag set in the coroutine would let dozens
            # of decodes queue up behind one another.
            self._partial_running = True
            asyncio.create_task(self._emit_partial())

    def _start_early(self) -> None:
        """Do the work that does not need to wait for the end of the utterance.

        The language is detected while the user is still talking. The transcript is started
        in the first moments of a pause: if it turns out to be the end, most of the decode is
        already done, and if the user goes on, it is discarded.
        """
        seg = self.segmenter
        if not seg.in_speech or not settings.asr_early_ms:
            return
        if self.limit.refusal(self.visitor):  # recognition is a paid call too
            return
        if self._routed is None and (
            seg.speech_frames * settings.frame_ms >= settings.asr_router_seconds * 1000
            or seg.silence_ms >= settings.asr_early_ms
        ):
            expected = self._expected_language(seg.speech_frames)
            self._routed = asyncio.create_task(self._language_of(seg.current_audio, expected))
        if self._routed is None or not self._routed.done() or self._routed.exception():
            return
        language = self._routed.result()
        hosted = self.assistant.asr.is_hosted(language)
        wait = settings.asr_early_hosted_ms if hosted else settings.asr_early_ms
        if seg.silence_ms < wait or (self._early and self._early[0] == seg.speech_frames):
            return
        task = asyncio.create_task(self._decode(seg.current_audio, language))
        self._early = (seg.speech_frames, task)

    def _expected_language(self, speech_frames: int) -> str | None:
        """The language of a yes or no we are waiting for. One word is too little to detect it
        by: a lone "हाँ" was taken for English and written "Ah"."""
        check = self.state.check
        short = 0 <= speech_frames * settings.frame_ms <= SHORT_ANSWER_S * 1000
        return check.language if check and short and check.language != "en" else None

    async def _language_of(self, audio, expected: str | None) -> str | None:
        return expected or await asyncio.to_thread(self.assistant.asr.route, audio)

    async def _decode(self, audio, language: str | None) -> tuple[Transcript, dict[str, float]]:
        trace = Trace(label="asr")
        async with self._asr_lock:
            heard = await asyncio.to_thread(self.assistant.transcribe, audio, trace, language)
        return heard, trace.stages

    @property
    def _heard_locally(self) -> bool:
        """Partials always run on the local model. When a hosted one will do the real work,
        because the speech is not clearly English, they are wrong and slow: the first question
        of every conversation waited 1 to 2 s behind one."""
        routed = self._routed
        if routed and routed.done() and not routed.exception():
            return not self.assistant.asr.is_hosted(routed.result())
        return not self.assistant.asr.is_hosted(None)

    @property
    def _partial_budget_ms(self) -> float:
        """How long a partial may take and still be certain to finish before the
        endpoint fires. 80% of the hangover leaves margin for scheduling jitter."""
        return 0.8 * settings.vad_min_silence_ms

    async def _emit_partial(self) -> None:
        try:
            if not self.partials.should_decode():
                return
            # Without a routed language a partial would detect it again on every decode.
            if self._routed and not self._routed.done():
                return
            language = self._routed.result() if self._routed else None
            async with self._asr_lock:
                started = time.monotonic()
                text = await asyncio.to_thread(self.partials.partial, language)
                elapsed_ms = (time.monotonic() - started) * 1000

            # Track the worst recent cost rather than an average: one slow decode is
            # enough to land on the endpoint, and decaying toward the fast case would
            # keep re-learning that the hard way.
            self._partial_ms = max(elapsed_ms, 0.7 * self._partial_ms)
            if self._partial_ms > self._partial_budget_ms:
                log.info(
                    "Disabling partial transcripts: %.0f ms per decode exceeds the "
                    "%.0f ms endpoint budget on this machine.",
                    self._partial_ms,
                    self._partial_budget_ms,
                )
            if text:
                await self.send_json({"type": "partial", "text": text})
        except Exception:
            log.exception("partial transcript failed")
        finally:
            self._partial_running = False

    async def on_utterance(self, audio, speech_frames: int = -1) -> None:
        trace = Trace(label="stream_turn")
        routed, early = self._routed, self._early
        self._routed = self._early = None
        if not await self._may_ask():
            self.partials.reset()
            return
        # Timed as the turn experiences it: "asr" is what the decode cost, "asr_wait" is how
        # much of that, plus any queueing behind another decode, came after the endpoint.
        with trace.stage("asr_wait"):
            heard = None
            if early and early[0] == speech_frames:
                with contextlib.suppress(Exception):
                    heard, stages = await early[1]
            if heard is None:
                language = self._expected_language(speech_frames)
                if routed:
                    with contextlib.suppress(Exception):
                        language = await routed
                heard, stages = await self._decode(audio, language)
        trace.stages.update(stages)
        self.partials.reset()

        if not heard:
            return
        await self.send_json(
            {
                "type": "final",
                "text": heard.text,
                "language": heard.language,
                "confident": heard.confident,
            }
        )
        self.language = heard.language
        self._response = asyncio.create_task(self.respond(heard, trace))

    async def on_image(self, encoded: str) -> None:
        await self.barge_in()
        if not await self._may_ask():
            return
        trace = Trace(label="photo_turn")
        try:
            data = base64.b64decode(encoded, validate=True)
            with trace.stage("vision"):
                sighting = await asyncio.to_thread(
                    read_photo, data, self.assistant.kb.graph, self.language, trace.t0
                )
        except ValueError as exc:  # binascii.Error is one too
            await self.send_json({"type": "error", "message": str(exc)})
            return
        await self.send_json({"type": "photo", "seen": sighting.seen})
        asked = Transcript(sighting.question, language=self.language, typed=True)
        unclear = None if sighting.question else "photo_unclear"
        self._response = asyncio.create_task(self.respond(asked, trace, unclear))

    async def on_text(self, text: str, language: str | None = None) -> None:
        text = " ".join(text.split())[:MAX_TEXT_CHARS]
        if not text:
            return
        await self.barge_in()
        if not await self._may_ask():
            return
        if language not in settings.languages:
            language = detect_text_language(text)
        self.language = language
        await self.send_json(
            {"type": "final", "text": text, "language": language, "confident": True}
        )
        asked = Transcript(text, language=language, typed=True)
        self._response = asyncio.create_task(self.respond(asked, Trace(label="text_turn")))

    # -- output ---------------------------------------------------------------

    def _reply_stream(self, heard: Transcript, trace: Trace, phrase_key: str | None = None):
        if not heard.confident:
            phrase_key = "repeat"
        if phrase_key:
            self._route = phrase_key
            return self.assistant.stream_phrase(phrase_key, heard.language, trace)
        return self.assistant.stream_reply(
            heard.text,
            trace,
            history=list(self.history),
            state=self.state,
            language=heard.language,
            on_plan=self._remember_plan,
            spoken=not heard.typed,
        )

    def _remember_plan(self, plan) -> None:
        self._sources, self._route, self._links = plan.sources, plan.route, plan.links
        cited = [self.assistant.kb.graph.issues[i] for i in plan.cited]
        self._screen = {
            "faults": [{"code": i.code, "title": i.title, "device": i.device} for i in cited],
            "step": plan.step,
            "options": plan.options,
        }

    async def respond(self, heard: Transcript, trace: Trace, phrase_key: str | None = None) -> None:
        # Each reply has its own flag. Clearing a shared one would un-cancel the previous reply,
        # whose thread may still be busy synthesizing and not have looked at it yet.
        cancelled = self._cancel = threading.Event()
        self._sources, self._route, self._links, self._screen = [], "", [], {}
        loop = asyncio.get_running_loop()
        spoken: list[str] = []

        def produce() -> None:
            """Runs in the executor: pulls the pipeline generator, pushes to the socket.

            Blocking on each send gives backpressure -- generation cannot outrun the
            socket, which keeps memory bounded on a slow connection.
            """
            audible = False
            # The pipeline yields (sentence, None) once when a sentence is ready, then
            # (sentence, frame) for each of its audio frames. Frames without a sentence are
            # the "checking the manual" line.
            for sentence, frame in self._reply_stream(heard, trace, phrase_key):
                if cancelled.is_set():
                    break
                if frame is None:
                    _block_on(loop, self._announce(sentence, bool(spoken)))
                    spoken.append(sentence)
                if not audible:
                    _block_on(loop, self._start_audio())
                    audible = True
                if frame is not None:
                    self._audio_sent_s += frame.duration_s
                    _block_on(loop, self.send_bytes(frame.pcm))
            if audible and not cancelled.is_set():
                _block_on(loop, self.send_json({"type": "audio_end"}))

        try:
            await loop.run_in_executor(None, produce)
            await self.send_json({"type": "timings", **trace.as_dict()})
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except Exception:
            log.exception("response failed")
            with contextlib.suppress(Exception):
                await self.send_json({"type": "error", "message": "response failed"})
        finally:
            # Recorded even when barge-in cut the reply short: the user heard the part
            # that was spoken, so a follow-up pronoun may well refer to it. Storing
            # nothing would leave the next turn resolving against a gap.
            # A misheard turn is not remembered: its text is the guess we refused to use.
            if spoken and self.history.maxlen and heard.confident:
                self.history.append(Turn(user=heard.text, assistant=" ".join(spoken)))

    async def _announce(self, sentence: str, already_started: bool) -> None:
        payload = {"type": "reply", "text": sentence}
        if not already_started:  # these describe the turn, so send them once
            payload |= {"sources": [], "route": self._route, "links": []}
            if not is_refusal(sentence):  # "I don't have that" must not cite a page
                payload |= {"sources": self._sources, "links": self._links, **self._screen}
        await self.send_json(payload)

    async def _start_audio(self) -> None:
        self._playback_started = time.monotonic()
        self._audio_sent_s = 0.0
        await self.send_json({"type": "audio_start", "sample_rate": self.assistant.tts.sample_rate})

    @property
    def likely_playing(self) -> bool:
        """Is the client probably still playing audio we already sent?

        An estimate, deliberately: the alternative is a client-side `playback_done`
        message, which adds a round trip to the interrupt path and still lies whenever
        a packet is delayed. Erring toward "yes" is the cheap direction -- a spurious
        interrupt on an idle client is a no-op there.
        """
        if self._playback_started is None:
            return False
        return (time.monotonic() - self._playback_started) < self._audio_sent_s + 0.3

    async def barge_in(self) -> None:
        """User started talking over the assistant: stop speaking, now."""
        task = self._response
        generating = task is not None and not task.done()
        if not generating and not self.likely_playing:
            return

        if generating:
            self._cancel.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            self._response = None

        # Sent even when there is nothing left to generate: the audio the user is
        # talking over is already buffered in the browser, and only the client can
        # stop it.
        self._playback_started = None
        await self.send_json({"type": "interrupt"})

    async def reset(self) -> None:
        """Protocol-level clear: drop buffered audio, cancel the reply, forget the
        conversation. Closing the socket does the same by discarding the Session."""
        await self.barge_in()
        self.segmenter = UtteranceSegmenter(vad=self.segmenter.vad)
        self._routed = self._early = None
        self.partials.reset()
        self.history.clear()
        self.state.clear()

    async def flush(self) -> None:
        for event in self.segmenter.flush():
            if event.type is EventType.UTTERANCE:
                await self.send_json({"type": "vad", "state": "speech_end"})
                await self.on_utterance(event.audio, event.speech_frames)

    async def close(self) -> None:
        self._cancel.set()
        if self._response and not self._response.done():
            self._response.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._response


def _block_on(loop: asyncio.AbstractEventLoop, coro) -> None:
    """Run a coroutine on the event loop from a worker thread and wait for it."""
    asyncio.run_coroutine_threadsafe(coro, loop).result()


async def _wait_until_ready(websocket: WebSocket) -> bool:
    """False when the visitor left while the models were loading."""
    if app.state.ready.is_set():
        return True
    await websocket.send_json({"type": "warming"})
    ready = asyncio.create_task(app.state.ready.wait())
    try:
        while not ready.done():
            # The page sends nothing until it hears "ready", so anything but a
            # disconnection here can be dropped.
            message = asyncio.create_task(websocket.receive())
            await asyncio.wait({ready, message}, return_when=asyncio.FIRST_COMPLETED)
            if not message.done():
                message.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await message
            elif message.result()["type"] == "websocket.disconnect":
                return False
    finally:
        ready.cancel()
    return True


async def _receive(websocket: WebSocket, session: Session) -> dict:
    """The next message, or a disconnection once the visitor has been idle too long. A muted
    page can stream silence for ever, so audio by itself is not activity."""
    if not settings.idle_close_s:
        return await websocket.receive()
    left = session.last_active + settings.idle_close_s - time.monotonic()
    try:
        return await asyncio.wait_for(websocket.receive(), max(0.01, left))
    except TimeoutError:
        await websocket.close(1000, "idle")
        return {"type": "websocket.disconnect"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    if not await _wait_until_ready(websocket):
        return
    assistant = get_assistant()
    peer = websocket.client.host if websocket.client else None
    visitor = visitor_address(websocket.headers.get("x-forwarded-for"), peer)
    session = Session(websocket, assistant, app.state.limit, visitor)

    # The page tells visitors when what they say leaves this machine.
    hosted = assistant.asr.is_hosted(None) and assistant.llm_backend == "gemini"
    await session.send_json(
        {
            "type": "ready",
            "sample_rate": settings.sample_rate,
            "tts_sample_rate": assistant.tts.sample_rate,
            "asr_model": assistant.asr.model_size,
            "llm_backend": assistant.llm_backend,
            "hosted": hosted,
            "devices": [m.device for m in assistant.kb.graph.manuals],
        }
    )

    try:
        while True:
            message = await _receive(websocket, session)
            if message["type"] == "websocket.disconnect":
                break
            if (data := message.get("bytes")) is not None:
                await session.on_audio(data)
            elif (text := message.get("text")) is not None:
                payload = json.loads(text)
                command = payload.get("type")
                if command == "flush":
                    await session.flush()
                elif command == "image":
                    await session.on_image(str(payload.get("data", "")))
                elif command == "text":
                    await session.on_text(str(payload.get("text", "")), payload.get("language"))
                elif command == "hush":
                    await session.barge_in()
                elif command == "reset":
                    await session.reset()
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket session failed")
    finally:
        await session.close()


# Serve the demo UI last so it can't shadow the API routes above.
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def index():
        return FileResponse(FRONTEND_DIR / "index.html")
