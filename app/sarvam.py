"""Sarvam AI client: hosted speech recognition and synthesis for Indian languages.

Optional. Both halves fall back to the local models when a call fails, for the same
reason the LLM layer does: a dropped turn is worse than a slightly worse voice.
Request shapes follow https://docs.sarvam.ai/api-reference.
"""

from __future__ import annotations

import base64
import io

import numpy as np

from .config import settings
from .language import LANGUAGES

BASE_URL = "https://api.sarvam.ai"
TTS_SAMPLE_RATE = 22_050
MAX_STT_SECONDS = 30


class SarvamClient:
    def __init__(self, transport=None):
        import httpx

        if not settings.sarvam_api_key:
            raise RuntimeError("SARVAM_API_KEY is not set.")
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"api-subscription-key": settings.sarvam_api_key},
            timeout=15.0,
            transport=transport,
        )

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> tuple[str, str | None]:
        """(transcript, language code or None). `language=None` asks Sarvam to detect it."""
        from .audio import wav_bytes

        clip = audio[: MAX_STT_SECONDS * settings.sample_rate]
        response = self._http.post(
            "/speech-to-text",
            files={"file": ("turn.wav", wav_bytes(clip), "audio/wav")},
            data={
                "model": settings.sarvam_stt_model,
                "language_code": LANGUAGES[language].bcp47 if language else "unknown",
            },
        )
        response.raise_for_status()
        body = response.json()
        detected = (body.get("language_code") or "").split("-")[0]
        return body["transcript"].strip(), detected if detected in LANGUAGES else None

    def synthesize(self, text: str, language: str) -> np.ndarray:
        """int16 mono at TTS_SAMPLE_RATE."""
        import soundfile as sf

        response = self._http.post(
            "/text-to-speech",
            json={
                "text": text[:2500],
                "language_code": LANGUAGES[language].bcp47,
                "model": settings.sarvam_tts_model,
                "speaker": settings.sarvam_speaker,
                "speech_sample_rate": TTS_SAMPLE_RATE,
            },
        )
        response.raise_for_status()
        clips = []
        for encoded in response.json()["audios"]:
            samples, _ = sf.read(io.BytesIO(base64.b64decode(encoded)), dtype="int16")
            clips.append(samples if samples.ndim == 1 else samples[:, 0])
        return np.concatenate(clips) if clips else np.zeros(0, dtype=np.int16)
