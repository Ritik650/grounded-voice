"""Audio clean-up between the VAD and the recogniser.

Three steps, each solving a separate problem:

  high-pass   removes rumble and DC below the speech band, which otherwise dominates
              the level measurement in the next steps.
  denoise     spectral gating: estimate the noise floor per frequency from the quietest
              frames of the utterance itself and attenuate bins that do not rise above
              it. No model and no extra dependency.
  loudness    scales to a target speech RMS, so a quiet talker and a loud one reach
              Whisper at the same level. Applied last, on audio whose noise is gone.

Resampling to 16 kHz mono happens earlier, at the decode boundary (app/audio.py).

Whether denoising *helps* Whisper is an empirical question, not a given: Whisper was
trained on noisy audio, and suppression artefacts can cost more than the noise did.
eval/noise_eval.py measures it; the default below follows that measurement.
"""

from __future__ import annotations

import numpy as np

from .config import settings

FRAME = 512
HOP = 128
# About -50 dBFS. Quieter than this is room tone, not a quiet talker; amplifying it hands
# Whisper noise at speech level, and it answers with invented words.
ROOM_TONE_RMS = 0.003
_WINDOW = np.hanning(FRAME + 1)[:-1].astype(np.float32)


def high_pass(samples: np.ndarray, cutoff_hz: float = 80.0) -> np.ndarray:
    """Zero-phase high-pass with a smooth 40 Hz transition, done in the FFT domain."""
    spectrum = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(len(samples), 1 / settings.sample_rate)
    ramp = np.clip((freqs - (cutoff_hz - 40)) / 40, 0, 1)
    return np.fft.irfft(spectrum * ramp, len(samples)).astype(np.float32)


def denoise(samples: np.ndarray, strength: float = 1.0, floor: float = 0.1) -> np.ndarray:
    """Spectral subtraction with a gain floor.

    `floor` keeps a tenth of the original amplitude in suppressed bins. Gating to zero
    leaves isolated tones ("musical noise") that Whisper hears as speech.
    """
    if len(samples) < FRAME * 4:
        return samples
    padded = np.pad(samples, (FRAME, FRAME + HOP))
    count = 1 + (len(padded) - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    spectrum = np.fft.rfft(padded[index] * _WINDOW, axis=1)
    power = np.abs(spectrum) ** 2

    # The quietest 20% of frames inside the padding are pauses between words. Taking
    # them from this utterance tracks a noise source that changes between turns.
    inner = power[FRAME // HOP : -(FRAME // HOP + 1)]
    energy = inner.sum(axis=1)
    quiet = inner[energy <= np.quantile(energy, 0.2)]
    noise = quiet.mean(axis=0)

    gain = np.sqrt(np.maximum(1 - strength * noise / np.maximum(power, 1e-12), 0))
    gain = np.maximum(gain, floor)
    # Smooth over ~5 frames (40 ms) so the gain cannot flicker within a phoneme.
    # Edge padding, because a zero-padded average would fade the first and last word.
    padded_gain = np.pad(gain, ((2, 2), (0, 0)), mode="edge")
    gain = np.mean([padded_gain[i : i + count] for i in range(5)], axis=0)

    frames = np.fft.irfft(spectrum * gain, FRAME, axis=1) * _WINDOW
    out = np.zeros(len(padded))
    weight = np.zeros(len(padded))
    np.add.at(out, index, frames)
    np.add.at(weight, index, np.broadcast_to(_WINDOW**2, frames.shape))
    out /= np.maximum(weight, 1e-3)
    return out[FRAME : FRAME + len(samples)].astype(np.float32)


def normalize_loudness(
    samples: np.ndarray, target_dbfs: float = -23.0, max_gain_db: float = 30.0
) -> np.ndarray:
    """Scale speech to `target_dbfs` RMS without clipping.

    The level is measured on the louder half of the frames, so long pauses do not make
    a normal talker look quiet. Room tone is left alone.
    """
    usable = len(samples) // HOP * HOP
    if usable == 0:
        return samples
    rms = np.sqrt((samples[:usable].reshape(-1, HOP) ** 2).mean(axis=1))
    speech = float(np.sqrt((rms[rms >= np.median(rms)] ** 2).mean()))
    if speech < ROOM_TONE_RMS:
        return samples
    gain = min(10 ** (target_dbfs / 20) / speech, 10 ** (max_gain_db / 20))
    peak = float(np.abs(samples).max())
    return (samples * min(gain, 0.99 / peak)).astype(np.float32)


def preprocess(samples: np.ndarray, mode: str | None = None) -> np.ndarray:
    """`mode`: off | normalize (high-pass + loudness) | denoise (all three)."""
    mode = mode or settings.audio_preprocess
    if mode == "off" or samples.size == 0:
        return samples
    if mode not in {"normalize", "denoise"}:
        raise ValueError(f"Unknown preprocessing mode {mode!r}: off, normalize, denoise")
    samples = high_pass(samples)
    if mode == "denoise":
        samples = denoise(samples)
    return normalize_loudness(samples)
