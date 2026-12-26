from __future__ import annotations

import base64
import json
import re

import numpy as np
import pytest

from app import llm
from app.asr import ASR, RoutedASR, SarvamASR, Transcript
from app.audio import wav_bytes
from app.config import model_source, settings
from app.language import PHRASES, detect_text_language, phrase
from app.tts import TTS, SarvamEngine

from .conftest import requires_piper


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the internet light is orange", "en"),
        ("राउटर की लाइट नारंगी है", "hi"),
        ("LG वॉशिंग मशीन में OE error आ रहा है", "hi"),
        ("ரூட்டர் விளக்கு ஆரஞ்சு நிறத்தில் உள்ளது", "ta"),
        ("E4?", "en"),
        ("123", "en"),
    ],
)
def test_text_language_follows_the_script(text, expected):
    assert detect_text_language(text) == expected


def test_every_phrase_exists_in_every_language_and_its_own_script():
    for key in PHRASES:
        for language in settings.languages:
            assert detect_text_language(phrase(key, language)) == language


def test_refusal_is_recognised_in_every_language():
    assert all(llm.is_refusal(phrase("no_context", code)) for code in settings.languages)
    assert not llm.is_refusal("The plan costs eighty dollars.")


def test_hindi_sentences_split_on_the_danda(monkeypatch):
    class Hindi:
        name = "hindi"

        def stream(self, question, context, history=None):
            yield "राउटर बंद करें। फिर एक मिनट रुकें।"

    monkeypatch.setitem(llm.BACKENDS, "hindi", Hindi)
    llm.get_llm.cache_clear()
    assert len(list(llm.stream_sentences("q", "ctx", backend="hindi"))) == 2
    llm.get_llm.cache_clear()


def test_prompt_asks_for_the_users_language():
    assert "Answer in Hindi" in llm.build_prompt("राउटर बंद है", "ctx")
    assert "Answer in" not in llm.build_prompt("the router is off", "ctx")


def test_each_language_gets_its_own_voice(monkeypatch):
    tts = TTS(engine="null")
    assert tts.engine_for("hello") is not tts.engine_for("नमस्ते")
    assert tts.engine_for("नमस्ते") is tts.engine_for("फिर से")


def _sarvam(monkeypatch, handler):
    import httpx

    from app.sarvam import SarvamClient

    monkeypatch.setattr(settings, "sarvam_api_key", "test-key")
    return SarvamClient(transport=httpx.MockTransport(handler))


def test_sarvam_requests_match_the_documented_shape(monkeypatch):
    import httpx

    seen = {}

    def handler(request):
        assert request.headers["api-subscription-key"] == "test-key"
        if request.url.path == "/speech-to-text":
            assert b'name="file"' in request.content and b"unknown" in request.content
            return httpx.Response(200, json={"transcript": "नमस्ते", "language_code": "hi-IN"})
        seen.update(json.loads(request.content))
        audio = base64.b64encode(wav_bytes(np.ones(2205, np.float32) * 0.1, 22_050)).decode()
        return httpx.Response(200, json={"audios": [audio]})

    client = _sarvam(monkeypatch, handler)
    assert client.transcribe(np.zeros(16_000, np.float32)) == ("नमस्ते", "hi")
    assert client.synthesize("वणக்கம்", "ta").shape == (2205,)
    assert seen["language_code"] == "ta-IN"


def test_sarvam_failures_fall_back_to_local_models(monkeypatch):
    import httpx

    client = _sarvam(monkeypatch, lambda request: httpx.Response(429))

    engine = SarvamEngine("en", client=client)
    engine._local = TTS(engine="null").engine
    assert engine.synthesize("hello there").size > 0

    asr = SarvamASR.__new__(SarvamASR)
    asr.client, asr.router, asr.english = client, None, None
    monkeypatch.setattr(SarvamASR, "transcribe", lambda self, audio, **kw: Transcript("local"))
    assert asr.transcribe_final(np.zeros(16_000, np.float32)).text == "local"


@pytest.mark.parametrize(
    ("guess", "prob", "expected"),
    [("en", 0.999, "fast"), ("en", 0.98, "multilingual"), ("hi", 0.999, "multilingual")],
)
def test_only_confident_english_takes_the_fast_path(monkeypatch, guess, prob, expected):
    class Fake:
        def detect_language(self, audio):
            return guess, prob

        def transcribe(self, audio, **kwargs):
            return Transcript("fast")

    asr = RoutedASR.__new__(RoutedASR)
    asr.router = asr.english = Fake()
    monkeypatch.setattr(ASR, "transcribe", lambda self, audio, **kw: Transcript("multilingual"))
    assert asr.transcribe(np.zeros(16_000, np.float32)).text == expected


@pytest.mark.parametrize(
    ("detected", "expected"),
    [("hi", "tuned"), ("ta", "multilingual"), ("en", "multilingual")],
)
def test_only_hindi_takes_the_fine_tuned_model(monkeypatch, detected, expected):
    class Tuned:
        def transcribe(self, audio, **kwargs):
            assert kwargs["language"] == "hi"
            return Transcript("tuned", "hi")

    asr = RoutedASR.__new__(RoutedASR)
    asr.hindi, asr.model = Tuned(), type("Model", (), {})()
    monkeypatch.setattr(ASR, "detect_language", lambda self, audio: (detected, 0.8))
    monkeypatch.setattr(
        ASR, "transcribe", lambda self, audio, language, **kw: Transcript("multilingual", language)
    )
    heard = asr.transcribe(np.zeros(16_000, np.float32))
    assert (heard.text, heard.language, heard.language_prob) == (expected, detected, 0.8)
    assert asr.transcribe(np.zeros(16_000, np.float32), language="hi").text == "tuned"


def test_without_the_fine_tuned_model_the_app_still_starts(monkeypatch):
    def load(self, name=None, *args, **kwargs):
        self.model_size = name or "small"
        if name and "whisper-small-hi" in name and offline:
            raise ConnectionError("no internet, and it was never downloaded")

    monkeypatch.setattr(ASR, "__init__", load)
    monkeypatch.setattr(ASR, "multilingual", True)
    monkeypatch.setattr(RoutedASR, "device", "cpu", raising=False)
    monkeypatch.setattr(RoutedASR, "compute_type", "int8", raising=False)
    offline = True
    assert RoutedASR().hindi is None
    offline = False
    assert RoutedASR().hindi.model_size == settings.asr_hindi_model
    monkeypatch.setattr(settings, "asr_hindi_model", "")
    assert RoutedASR().hindi is None


def test_the_hindi_model_is_pinned_to_one_commit(tmp_path):
    default = type(settings).model_fields["asr_hindi_model"].default
    repo, revision = model_source(default)
    assert repo == "Ritik1825/whisper-small-hi" and re.fullmatch("[0-9a-f]{40}", revision)
    assert model_source("small") == ("small", None)
    folder = tmp_path / "me@home"
    folder.mkdir()
    assert model_source(str(folder)) == (str(folder), None)


def test_confident_english_never_leaves_the_machine(monkeypatch):
    class Hosted:
        def transcribe(self, audio):
            raise AssertionError("English was sent to the hosted engine")

    asr = SarvamASR.__new__(SarvamASR)
    asr.client = Hosted()
    monkeypatch.setattr(SarvamASR, "route", lambda self, audio: "en")
    monkeypatch.setattr(SarvamASR, "transcribe", lambda self, audio, **kw: Transcript("local"))
    assert asr.transcribe_final(np.zeros(16_000, np.float32)).text == "local"


def test_a_failed_model_admits_it_instead_of_denying_the_manual(monkeypatch):
    class Down:
        name = "down"

        def stream(self, question, context, history=None):
            raise RuntimeError("503")
            yield

    monkeypatch.setitem(llm.BACKENDS, "down", Down)
    llm.get_llm.cache_clear()
    reply = " ".join(llm.stream_sentences("राउटर बंद है", "ctx", backend="down"))
    assert reply == phrase("service_busy", "hi")
    llm.get_llm.cache_clear()


def test_scoring_keeps_indic_vowel_signs():
    """Whisper's basic normaliser deletes combining marks, which makes these two equal."""
    from eval.multilingual_wer import normalize

    assert normalize("की") != normalize("क")
    assert normalize("மின்") != normalize("மன")
    assert normalize("राउटर की लाइट, नारंगी है।") == "राउटर की लाइट नारंगी है"


def test_long_openings_are_cut_once_at_a_clause():
    from app.tts import opening_clause

    long = "For E7, outdoor fan motor lock, the part is the outdoor fan motor or the main PCB."
    pieces = opening_clause(long)
    assert len(pieces) == 2 and " ".join(pieces) == long
    assert opening_clause("E7, outdoor fan motor lock.") == ["E7, outdoor fan motor lock."]


@requires_piper
@pytest.mark.parametrize(
    ("language", "text"),
    [("hi", "राउटर की इंटरनेट लाइट नारंगी है"), ("ta", "வாஷிங் மெஷின் கதவு திறக்கவில்லை")],
)
def test_spoken_question_is_answered_in_its_own_language(asr, tts, language, text):
    """Voice, recognition and language detection agree, end to end."""
    if not settings.piper_path(language).exists():
        pytest.skip("voice not downloaded")
    from app.audio import resample

    speech = tts.synthesize(text).astype(np.float32) / 32767
    heard = asr.transcribe(resample(speech, tts.sample_rate, 16_000))
    assert heard.language == language
    assert detect_text_language(heard.text) == language


def test_sarvam_speech_is_passed_on_as_it_arrives(monkeypatch):
    import httpx

    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/text-to-speech/stream"
        assert body["output_audio_codec"] == "linear16" and body["language_code"] == "hi-IN"
        return httpx.Response(200, content=b"\1\0" * 10_000 + b"\1")  # ends mid-sample

    engine = SarvamEngine("hi", client=_sarvam(monkeypatch, handler))
    frames = list(engine.stream("तैयार", frame_ms=200))
    assert len(frames) == 3 and all(len(f.pcm) % 2 == 0 for f in frames)
    assert sum(len(f.pcm) for f in frames) == 20_000


def test_a_failed_stream_uses_the_local_voice_or_stays_silent_when_there_is_none(monkeypatch):
    import httpx

    engine = SarvamEngine("hi", client=_sarvam(monkeypatch, lambda _: httpx.Response(500)))
    engine._local = TTS(engine="null").engine
    assert list(engine.stream("तैयार"))
    monkeypatch.setattr(settings, "hosted_only", True)
    assert list(engine.stream("तैयार")) == []


def test_hosted_only_loads_no_local_speech_model(monkeypatch):
    import httpx

    from app import asr as asr_module
    from app import tts as tts_module

    def never(*args, **kwargs):
        raise AssertionError("a local speech model was loaded")

    monkeypatch.setattr(asr_module, "ASR", never)
    monkeypatch.setattr(tts_module, "PiperEngine", never)
    monkeypatch.setattr(settings, "sarvam_api_key", "test-key")
    monkeypatch.setattr(settings, "hosted_only", True)
    asr = asr_module.build_asr()
    assert TTS(engine="sarvam").engine.name == "sarvam"
    asr.client = _sarvam(monkeypatch, lambda _: httpx.Response(500))
    heard = asr.transcribe_final(np.zeros(16_000, np.float32))
    assert heard and not heard.confident, "a failure must lead to asking again, not to silence"


def test_scores_compare_two_models_on_the_same_clips():
    from eval.scoring import change, score

    said = [("a b c d", "a b c d"), ("e f g h", "e f g h")] * 10
    heard = [(ref, ref.replace("b", "x")) for ref, _ in said]
    assert score(said)["wer"] == 0 and score(heard)["wer"] == 0.125
    gain = change(heard, said)
    assert gain["wer"] == -0.125 and gain["wer_ci95"][1] < 0
    # Twenty clips of two sentences are two independent samples, not twenty.
    by_sentence = score(heard, groups=[ref for ref, _ in said])
    assert by_sentence["wer"] == 0.125 and by_sentence["wer_ci95"] == [0.0, 0.25]


@pytest.mark.parametrize("text", ["एरर कोड F03", "एरर कोड एफ तीन", "f3 आ रहा है"])
def test_a_fault_code_counts_however_it_is_written(text):
    from eval.scoring import fault_codes

    assert fault_codes(text) == {"F3"}
