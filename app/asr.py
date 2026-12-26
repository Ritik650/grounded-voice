"""Speech recognition: faster-whisper (CTranslate2) wrapped for batch and streaming use.

Whisper is not a streaming model -- it consumes a fixed 30 s window and emits text for
all of it. Two consequences drive the design here:

  * Utterance-level ASR (the final transcript) is triggered by the VAD's endpoint, not
    by a timer. That gives Whisper a complete phrase, which is what it is good at.
  * Partial transcripts are re-decodes of the growing buffer. They are *provisional*
    and can rewrite earlier words as more context arrives -- fine for on-screen
    feedback, never used to trigger the LLM.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import load_audio
from .config import model_source, settings
from .language import detect_text_language

try:
    from faster_whisper import WhisperModel
except ImportError:  # the hosted-only image leaves it out
    WhisperModel = object

log = logging.getLogger(__name__)

# Whisper is trained on 30 s windows that always contain speech, so on near-silence it
# confabulates -- overwhelmingly with the phrases below (subtitle-corpus artefacts).
HALLUCINATION_PHRASES = {
    "thank you.",
    "thanks for watching!",
    "thank you for watching.",
    "you",
    ".",
    "bye.",
    "please subscribe.",
    "subtitles by the amara.org community",
    "धन्यवाद",
    "धन्यवाद।",
    "நன்றி",
    "நன்றி.",
}


class _CachingWhisper(WhisperModel):
    """WhisperModel that remembers its last encoder pass.

    Detecting the language and transcribing both start by encoding the same 30 s window,
    and the encoder is most of Whisper's cost on a short utterance. faster-whisper runs
    it twice; keeping one result makes language detection nearly free.
    """

    _last: tuple[np.ndarray, object] | None = None
    window_frames: int | None = None  # encode only this much of the padded 30 s

    def encode(self, features: np.ndarray):
        if self.window_frames:
            features = np.ascontiguousarray(features[..., : self.window_frames])
        if self._last is not None and np.array_equal(self._last[0], features):
            return self._last[1]
        output = super().encode(features)
        self._last = (features.copy(), output)
        return output


@dataclass
class Transcript:
    text: str
    language: str = "en"
    language_prob: float = 1.0  # share among the supported languages, not all 99
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    duration_s: float = 0.0
    typed: bool = False  # typed, tapped or read from a photo: nothing in it was misheard

    def __bool__(self) -> bool:
        return bool(self.text.strip())

    @property
    def confident(self) -> bool:
        """Good enough to act on. Hosted engines report no scores and always pass."""
        return (
            self.avg_logprob >= settings.asr_min_logprob
            and self.no_speech_prob <= settings.asr_max_no_speech
        )


class ASR:
    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        window_s: int | None = None,
    ):
        """`window_s`: encode this many seconds instead of 30, for clips well inside it."""
        self.window_s = window_s
        self.model_size = model_size or settings.asr_model_size
        self.device = device or settings.asr_device
        self.compute_type = compute_type or settings.asr_compute_type
        if self.device == "cuda":
            _expose_cuda_libraries()
        source, revision = model_source(self.model_size)
        self.model = _CachingWhisper(
            source,
            revision=revision,
            device=self.device,
            compute_type=self.compute_type,
            num_workers=1,
            cpu_threads=settings.asr_threads or min(8, max(1, (os.cpu_count() or 2) // 2)),
        )

    @property
    def multilingual(self) -> bool:
        return self.model.model.is_multilingual

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        """Most likely *supported* language, with its share of the supported mass."""
        if not self.multilingual:
            return "en", 1.0
        if settings.asr_language != "auto":
            return settings.asr_language, 1.0
        # transcribe() drops the final padding frame before encoding. Dropping it here too
        # makes the two inputs identical, which is what lets the encoder cache hit.
        features = self.model.feature_extractor(audio)[..., :-1]
        _, _, ranked = self.model.detect_language(features=features)
        probs = {code: p for code, p in ranked if code in settings.languages}
        total = sum(probs.values())
        if total <= 0:
            return "en", 0.0
        best = max(probs, key=probs.get)
        return best, probs[best] / total

    def transcribe(
        self,
        audio: np.ndarray,
        beam_size: int | None = None,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> Transcript:
        """Transcribe float32 mono @ 16 kHz, detecting the language unless given one."""
        if audio.size < settings.sample_rate // 10:  # < 100 ms is never a word
            return Transcript(text="")

        audio = audio.astype(np.float32, copy=False)
        language_prob = 1.0
        if language is None:
            language, language_prob = self.detect_language(audio)
        # The hint is a list of English product terms. Prompting a Hindi or Tamil decode
        # with English text pulls the output towards English.
        if language != "en":
            initial_prompt = None

        # Six seconds of slack: with less, the decoder does not notice the speech has ended.
        fits = self.window_s and len(audio) / settings.sample_rate <= self.window_s - 6
        self.model.window_frames = self.window_s * 100 if fits else None

        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=beam_size if beam_size is not None else settings.asr_beam_size,
            # Our own segmenter already removed the silence; letting Whisper's VAD cut
            # again would trim word onsets a second time.
            vad_filter=False,
            # Each utterance is decoded independently. Carrying context across turns
            # sounds appealing but is the main driver of runaway repetition loops.
            condition_on_previous_text=False,
            without_timestamps=True,
            # Whisper can fall into a repetition loop, run to its 448-token limit, and then
            # retry at five more temperatures: 26 s for one 3 s Tamil question. Speech
            # peaks at 20 tokens a second across these languages (FLEURS), so double that is a
            # loop, and one retry is all a waiting user can afford.
            max_new_tokens=min(440, 40 + int(40 * len(audio) / settings.sample_rate)),
            temperature=[0.0, 0.4],
            initial_prompt=initial_prompt,
        )

        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        avg_logprob = float(np.mean([s.avg_logprob for s in segments])) if segments else 0.0
        no_speech = float(np.mean([s.no_speech_prob for s in segments])) if segments else 1.0

        if _is_hallucination(text, no_speech):
            text = ""

        return Transcript(
            text=text,
            language=language,
            language_prob=language_prob,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech,
            duration_s=len(audio) / settings.sample_rate,
        )

    def route(self, audio: np.ndarray) -> str | None:
        """ "en" when this is confidently English, else None: let the main model decide."""
        return None

    def is_hosted(self, language: str | None) -> bool:
        """Would the final decode of this language leave the machine?"""
        return False

    def transcribe_final(self, audio: np.ndarray, **kwargs) -> Transcript:
        """The decode that drives an answer. Hosted engines override this one only."""
        return self.transcribe(audio, **kwargs)

    def transcribe_file(self, path: str | Path, **kwargs) -> Transcript:
        return self.transcribe(load_audio(path), **kwargs)


class RoutedASR(ASR):
    """Fast path for English, a fine-tuned model for Hindi, the multilingual one for the rest.

    Only a confident "English" is trusted from the router. Any other verdict, or a
    hesitant one, goes to the larger model, which detects the language itself. The Hindi
    model cannot do that: fine-tuning left it hearing half of all Tamil as another language.
    """

    english: ASR | None = None
    router: ASR | None = None
    hindi: ASR | None = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if settings.asr_english_model and self.multilingual and settings.asr_language == "auto":
            self.english = ASR(
                settings.asr_english_model,
                self.device,
                self.compute_type,
                window_s=settings.asr_english_window_s,
            )
            self.router = ASR(settings.asr_router_model, self.device, self.compute_type)
        if settings.asr_hindi_model and self.multilingual and "hi" in settings.languages:
            try:  # it is downloaded on the first start
                self.hindi = ASR(settings.asr_hindi_model, self.device, self.compute_type)
            except Exception as exc:
                log.warning(
                    "The Hindi model could not be loaded (%s); using %s for Hindi.",
                    type(exc).__name__,
                    self.model_size,
                )

    def route(self, audio: np.ndarray) -> str | None:
        if not self.router or audio.size < settings.sample_rate // 10:
            return None
        guess, prob = self.router.detect_language(audio.astype(np.float32, copy=False))
        return "en" if guess == "en" and prob >= settings.asr_router_threshold else None

    def transcribe(self, audio: np.ndarray, *args, language: str | None = None, **kwargs):
        """`language="en"` skips detection, for a caller that has already routed this turn."""
        if (language or self.route(audio)) == "en" and self.english:
            return self.english.transcribe(audio, *args, language="en", **kwargs)
        if self.hindi and audio.size >= settings.sample_rate // 10:
            prob = 1.0
            if language is None:  # the encoder pass is kept, so Tamil pays for it only once
                self.model.window_frames = None
                language, prob = self.detect_language(audio.astype(np.float32, copy=False))
            if language == "hi":
                heard = self.hindi.transcribe(audio, *args, language="hi", **kwargs)
            else:
                heard = super().transcribe(audio, *args, language=language, **kwargs)
            heard.language_prob = prob
            return heard
        return super().transcribe(audio, *args, language=language, **kwargs)


class SarvamASR(RoutedASR):
    """Sarvam for everything that is not confidently English, with local Whisper behind it.

    Partials always run locally: they re-decode the growing buffer about once a second,
    which would be a paid network call each time for text that is thrown away.
    """

    def __init__(self, client=None, **kwargs):
        from .sarvam import SarvamClient

        self.client = client or SarvamClient()
        super().__init__(**kwargs)

    def is_hosted(self, language: str | None) -> bool:
        return language != "en"

    def transcribe_final(self, audio: np.ndarray, language: str | None = None, **kwargs):
        if (language or self.route(audio)) == "en":
            return self.transcribe(audio, language="en", **kwargs)
        try:
            text, detected = self.client.transcribe(audio)
        except Exception as exc:
            log.warning("Sarvam ASR failed (%s); using local Whisper.", type(exc).__name__)
            return self.transcribe(audio, **kwargs)
        return Transcript(
            text=text,
            language=detected or detect_text_language(text),
            duration_s=len(audio) / settings.sample_rate,
        )


class HostedASR:
    """Sarvam for every language, with nothing local behind it. There are no partial
    transcripts: each would be a paid call for text that is thrown away."""

    def __init__(self, client=None):
        from .sarvam import SarvamClient

        self.client = client or SarvamClient()
        self.model_size = settings.sarvam_stt_model

    def route(self, audio: np.ndarray) -> str | None:
        return None

    def is_hosted(self, language: str | None) -> bool:
        return True

    def transcribe(self, audio: np.ndarray, **kwargs) -> Transcript:
        return Transcript(text="")

    def transcribe_final(self, audio: np.ndarray, **kwargs) -> Transcript:
        seconds = len(audio) / settings.sample_rate
        try:
            text, detected = self.client.transcribe(audio)
        except Exception as exc:
            log.warning("Sarvam ASR failed (%s); asking to repeat.", type(exc).__name__)
            return Transcript(text="…", avg_logprob=-math.inf, duration_s=seconds)
        return Transcript(text, detected or detect_text_language(text), duration_s=seconds)


def build_asr() -> ASR | HostedASR:
    if settings.hosted_only:
        return HostedASR()
    if settings.asr_engine == "sarvam":
        try:
            return SarvamASR()
        except RuntimeError as exc:
            log.warning("%s Using local Whisper.", exc)
    return RoutedASR()


def _expose_cuda_libraries() -> None:
    """Let CTranslate2 find cuBLAS/cuDNN when they came from pip (Windows only)."""
    if sys.platform != "win32":
        return
    for folder in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


def _is_hallucination(text: str, no_speech_prob: float) -> bool:
    stripped = text.strip().lower()
    if not stripped:
        return True
    if stripped in HALLUCINATION_PHRASES and no_speech_prob > 0.5:
        return True
    # A single token repeated to the end of the window is the classic loop failure.
    words = stripped.split()
    return len(words) > 8 and len(set(words)) <= 2


class StreamingTranscriber:
    """Emits provisional transcripts while the user is still speaking.

    Re-decoding the whole buffer each time is O(n^2) over an utterance, which is fine
    at conversational lengths (a few seconds) and much simpler than local-agreement
    streaming. `min_new_audio_s` throttles it so a fast talker can't queue up decodes
    faster than the CPU retires them.
    """

    def __init__(self, asr: ASR, min_new_audio_s: float = 1.0, initial_prompt: str | None = None):
        self.asr = asr
        self.min_new_audio_s = min_new_audio_s
        self.initial_prompt = initial_prompt
        self.reset()

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_decoded_len = 0
        self._last_text = ""

    @property
    def buffer(self) -> np.ndarray:
        return self._buffer

    def add_audio(self, samples: np.ndarray) -> None:
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float32, copy=False)])

    def set_audio(self, samples: np.ndarray) -> None:
        """Replace the buffer wholesale.

        Used by the streaming server so partials decode exactly the VAD's current
        utterance buffer -- pre-roll included -- instead of a parallel accumulation
        that starts late and clips the first word.
        """
        self._buffer = samples.astype(np.float32, copy=False)

    def should_decode(self) -> bool:
        new_samples = len(self._buffer) - self._last_decoded_len
        return new_samples >= self.min_new_audio_s * settings.sample_rate

    def partial(self, language: str | None = None) -> str | None:
        """Decode the buffer if enough new audio has arrived; None otherwise."""
        if not self.should_decode():
            return None
        self._last_decoded_len = len(self._buffer)
        # Greedy on partials: they are throwaway, and beam search would steal CPU
        # from the final decode that actually drives the answer.
        result = self.asr.transcribe(
            self._buffer, beam_size=1, initial_prompt=self.initial_prompt, language=language
        )
        if result.text and result.text != self._last_text:
            self._last_text = result.text
            return result.text
        return None

    def final(self, audio: np.ndarray | None = None) -> Transcript:
        result = self.asr.transcribe(
            self._buffer if audio is None else audio,
            beam_size=settings.asr_beam_size,
            initial_prompt=self.initial_prompt,
        )
        self.reset()
        return result
