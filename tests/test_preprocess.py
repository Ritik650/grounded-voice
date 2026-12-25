from __future__ import annotations

import numpy as np
import pytest

from app.asr import Transcript
from app.config import settings
from app.preprocess import denoise, high_pass, normalize_loudness, preprocess


def _bursts(level=0.1, seconds=3):
    """A tone that switches on and off, like words between pauses."""
    t = np.arange(16_000 * seconds) / 16_000
    return (level * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * t) > 0)).astype(np.float32)


def test_denoise_is_transparent_when_it_has_nothing_to_do():
    clean = _bursts()
    assert np.abs(denoise(clean, strength=0) - clean).max() < 1e-4


def test_denoise_raises_the_signal_to_noise_ratio():
    clean = _bursts()
    noisy = clean + np.random.default_rng(0).normal(0, 0.03, len(clean)).astype(np.float32)

    def error(x):
        return np.mean((x - clean) ** 2)

    assert error(denoise(noisy)) < 0.5 * error(noisy)


def test_high_pass_removes_rumble_but_not_speech():
    t = np.arange(16_000) / 16_000
    rumble, voice = np.sin(2 * np.pi * 30 * t), np.sin(2 * np.pi * 300 * t)
    assert np.abs(high_pass(rumble)).max() < 0.05
    assert np.abs(high_pass(voice) - voice).max() < 0.05


def test_quiet_and_loud_talkers_end_up_at_the_same_level():
    quiet, loud = normalize_loudness(_bursts(0.01)), normalize_loudness(_bursts(0.5))
    assert np.abs(quiet - loud).max() < 1e-3


def test_normalising_never_clips_or_amplifies_room_tone(silence_16k):
    spiky = _bursts(0.01)
    spiky[100] = 1.0
    assert np.abs(normalize_loudness(spiky)).max() <= 1.0
    assert np.array_equal(normalize_loudness(silence_16k), silence_16k)


@pytest.mark.parametrize("mode", ["off", "normalize", "denoise"])
@pytest.mark.parametrize("length", [0, 1, 100, 1000, 16_001])
def test_any_length_survives_every_mode(mode, length):
    out = preprocess(np.full(length, 0.01, np.float32), mode)
    assert len(out) == length and np.isfinite(out).all()


def test_confidence_thresholds():
    assert Transcript("ok", avg_logprob=-0.3, no_speech_prob=0.1).confident
    assert not Transcript("ok", avg_logprob=settings.asr_min_logprob - 0.1).confident
    assert not Transcript("ok", no_speech_prob=settings.asr_max_no_speech + 0.1).confident
