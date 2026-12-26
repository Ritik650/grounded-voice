"""Text to speech: Piper (VITS, ONNX Runtime).

Measured on this machine, Piper's first synthesis costs ~7.7 s and every subsequent
one runs at ~0.12x real time. That gap is ONNX Runtime's graph optimisation on first
inference, so `warmup()` is called at server start -- otherwise the first user of a
fresh process eats the whole cost and concludes the assistant is broken.

Output stays at the voice's native 22.05 kHz rather than being downsampled to the
16 kHz the input side uses. Speech intelligibility lives in exactly the band that
downsampling would remove, and the browser's AudioContext resamples for free on
playback, so the only cost is carrying a sample rate on the wire.
"""

from __future__ import annotations

import logging
import math
import os
import re
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import settings
from .language import LANGUAGES, detect_text_language, phrase

log = logging.getLogger(__name__)


@dataclass
class AudioFrame:
    pcm: bytes  # signed 16-bit little-endian mono
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate


class PiperEngine:
    name = "piper"

    def __init__(self, model_path: Path | None = None):
        from piper import PiperVoice, SynthesisConfig

        path = Path(model_path or settings.piper_model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Piper voice missing at {path}. Run: python scripts/download_models.py"
            )
        self.voice = PiperVoice.load(path)
        self.voice.session = _session(path)
        self.sample_rate = self.voice.config.sample_rate
        self._syn_config = SynthesisConfig(
            length_scale=settings.tts_length_scale, normalize_audio=True
        )

    def synthesize(self, text: str) -> np.ndarray:
        chunks = list(self.voice.synthesize(text, syn_config=self._syn_config))
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate([c.audio_int16_array for c in chunks])

    def stream(self, text: str, frame_ms: int | None = None) -> Iterator[AudioFrame]:
        """Yield fixed-size frames as Piper produces them.

        Slicing into small frames is what makes barge-in feel instant: the consumer
        can stop pulling between frames, so the worst-case delay between the user
        interrupting and the audio stopping is one frame, not one sentence.
        """
        frame_bytes = _frame_bytes(frame_ms or settings.tts_chunk_ms, self.sample_rate)
        tail = b""
        for chunk in self.voice.synthesize(text, syn_config=self._syn_config):
            buf = tail + chunk.audio_int16_bytes
            n_full = len(buf) // frame_bytes
            for i in range(n_full):
                yield AudioFrame(buf[i * frame_bytes : (i + 1) * frame_bytes], self.sample_rate)
            tail = buf[n_full * frame_bytes :]
        if tail:
            yield AudioFrame(tail, self.sample_rate)


def _session(path: Path):
    """Piper opens its model with ONNX Runtime's defaults, which start a thread per core and
    keep them spinning between calls. On a laptop with fast and slow cores that doubled the
    time to first audio (median 304 against 176 ms on a short sentence), and the spinning
    threads take time from recognition, which runs next."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.tts_threads or min(
        6, max(1, (os.cpu_count() or 2) // 2)
    )
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class NullEngine:
    """Test-only engine: a quiet tone whose length tracks the text.

    Lets CI exercise the full pipeline -- frame sizes, wire protocol, barge-in
    cancellation -- without downloading a 63 MB voice model. It is not a fallback
    voice; nobody should ever hear it.
    """

    name = "null"

    def __init__(self, sample_rate: int = 22_050):
        self.sample_rate = sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        duration = max(0.2, len(text.split()) / 3.0)  # ~180 wpm
        t = np.arange(int(duration * self.sample_rate)) / self.sample_rate
        return (0.05 * np.sin(2 * math.pi * 220 * t) * 32767).astype(np.int16)

    def stream(self, text: str, frame_ms: int | None = None) -> Iterator[AudioFrame]:
        frame_bytes = _frame_bytes(frame_ms or settings.tts_chunk_ms, self.sample_rate)
        pcm = self.synthesize(text).tobytes()
        for i in range(0, len(pcm), frame_bytes):
            yield AudioFrame(pcm[i : i + frame_bytes], self.sample_rate)


class SarvamEngine:
    """Sarvam Bulbul for one language, falling back to the local voice on any failure.

    In the hosted-only demo there is no local voice, so a failure is silent: the page still
    shows the words."""

    name = "sarvam"
    streams = True  # the first sound does not wait for the end of the text

    def __init__(self, language: str, client=None):
        from .sarvam import TTS_SAMPLE_RATE, SarvamClient

        self.language = language
        self.sample_rate = TTS_SAMPLE_RATE
        self._client = client or SarvamClient()
        self._local = None

    def synthesize(self, text: str) -> np.ndarray:
        try:
            return self._client.synthesize(text, self.language)
        except Exception as exc:
            return self._without_sarvam(text, exc)

    def _without_sarvam(self, text: str, exc: Exception) -> np.ndarray:
        if settings.hosted_only:
            log.warning("Sarvam TTS failed (%s); this sentence is not spoken.", type(exc).__name__)
            return np.zeros(0, dtype=np.int16)
        log.warning("Sarvam TTS failed (%s); using the local voice.", type(exc).__name__)
        self._local = self._local or _build_engine("auto", self.language)
        return self._local.synthesize(text)

    def stream(self, text: str, frame_ms: int | None = None) -> Iterator[AudioFrame]:
        size = _frame_bytes(frame_ms or settings.tts_chunk_ms, self.sample_rate)
        buffer, spoken = b"", False
        try:
            for data in self._client.stream(text, self.language):
                buffer += data
                while len(buffer) >= size:
                    yield AudioFrame(buffer[:size], self.sample_rate)
                    buffer, spoken = buffer[size:], True
        except Exception as exc:
            if spoken:  # starting the sentence again in another voice would be worse
                log.warning("Sarvam TTS stopped part way (%s).", type(exc).__name__)
            else:
                buffer = self._without_sarvam(text, exc).tobytes()
        buffer = buffer[: len(buffer) // 2 * 2]
        for i in range(0, len(buffer), size):
            yield AudioFrame(buffer[i : i + size], self.sample_rate)


class TTS:
    """Engine-agnostic facade used by the pipeline and the WebSocket handler.

    One voice per language, chosen from the script of the text itself. Every voice used
    here is 22.05 kHz, so the client is told one sample rate per reply; an engine that
    disagreed would play back at the wrong pitch, hence the check.
    """

    def __init__(self, engine: str | None = None):
        self._engine_name = engine or settings.tts_engine
        self.engine = _build_engine(self._engine_name, "en")
        self.sample_rate = self.engine.sample_rate
        self._engines = {"en": self.engine}
        # "Checking the manual", ready to play without waiting for any voice.
        self.checking: dict[str, list[AudioFrame]] = {}

    def engine_for(self, text: str):
        language = detect_text_language(text)
        if language not in self._engines:
            engine = _build_engine(self._engine_name, language)
            if engine.sample_rate != self.sample_rate:
                raise ValueError(
                    f"{language} voice is {engine.sample_rate} Hz, expected {self.sample_rate}"
                )
            self._engines[language] = engine
        return self._engines[language]

    def synthesize(self, text: str) -> np.ndarray:
        return self.engine_for(text).synthesize(text)

    def stream(self, text: str, frame_ms: int | None = None) -> Iterator[AudioFrame]:
        engine = self.engine_for(text)
        pieces = [text] if getattr(engine, "streams", False) else opening_clause(text)
        for piece in pieces:
            yield from engine.stream(piece, frame_ms=frame_ms)

    def to_wav(self, text: str, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(self.synthesize(text).tobytes())
        return path

    def warmup(self) -> float:
        """Pay the first-inference cost at startup. Returns seconds spent."""
        import time

        start = time.perf_counter()
        for language in settings.languages:
            if language in CHECKING_LANGUAGES:
                self.checking[language] = list(self.stream(phrase("checking", language)))
            else:
                self.synthesize(WARMUP_TEXT[language])
        elapsed = time.perf_counter() - start
        log.info("TTS warmup (%s) took %.2fs", self.engine.name, elapsed)
        return elapsed


def opening_clause(text: str) -> list[str]:
    """Split a long sentence after its first clause, so that clause can play sooner.

    Synthesis time grows with length and nothing is heard until the whole piece is done. Only
    one cut, at a comma or colon where a speaker would pause anyway: intonation is planned
    per piece, and more cuts sound like a list.
    """
    if len(text) < 60:
        return [text]
    for match in re.finditer(r"[,:;](?=\s)", text):
        if match.end() >= 12 and len(text) - match.end() >= 20:
            return [text[: match.end()], text[match.end() :].strip()]
    return [text]


WARMUP_TEXT = {"en": "Ready.", "hi": "तैयार।", "ta": "தயார்."}
# English answers start soon enough that the line would only delay them.
CHECKING_LANGUAGES = ("hi", "ta")


def _build_engine(name: str, language: str = "en"):
    path = settings.piper_path(language)
    if name == "sarvam" and language == "en" and not settings.hosted_only:
        name = "auto"  # the local English voice is good, and starts sooner
    if name == "sarvam":
        try:
            return SarvamEngine(language)
        except RuntimeError as exc:
            log.warning("%s Using the local voice.", exc)
            name = "auto"
    if name == "auto":
        name = "piper" if path.exists() else "null"
        if name == "null":
            log.warning(
                "No %s Piper voice found; using the silent test engine.", LANGUAGES[language].name
            )
    if name == "piper":
        return PiperEngine(path)
    if name == "null":
        return NullEngine()
    raise ValueError(f"Unknown TTS engine {name!r}. Options: auto, piper, sarvam, null")


def _frame_bytes(frame_ms: int, sample_rate: int) -> int:
    # Even byte count: an odd split would tear a 16-bit sample across two frames.
    return max(2, (frame_ms * sample_rate // 1000) * 2)
