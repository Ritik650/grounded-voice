"""Scoring of transcripts, with few imports: the training notebook uses it on Kaggle too."""

from __future__ import annotations

import random
import unicodedata

import jiwer

from app.manuals import _codes, _loose
from app.quantities import latin_codes


def normalize(text: str) -> str:
    """Lowercase, NFC, and punctuation to spaces.

    Combining marks are kept. Whisper's own "basic" normaliser strips them, which deletes
    the vowel signs of Indic scripts and reports a flatteringly low error rate.
    """
    text = unicodedata.normalize("NFC", text.lower())
    text = "".join(" " if unicodedata.category(ch)[0] in "PSC" else ch for ch in text)
    return " ".join(text.split())


def score(pairs: list[tuple[str, str]], groups: list | None = None) -> dict:
    """Corpus WER/CER of (reference, heard) pairs, with 95% bootstrap intervals over clips.

    `groups` names the sentence each clip reads. FLEURS has several people read the same one,
    and those clips are not independent, so whole sentences are then resampled instead.
    """
    counts = _counts(pairs)
    draws = [_rates(counts, ids) for ids in _resamples(len(pairs), groups)]
    wer, cer = _rates(counts, range(len(pairs)))
    return {
        "wer": round(wer, 4),
        "wer_ci95": _interval([w for w, _ in draws]),
        "cer": round(cer, 4),
        "cer_ci95": _interval([c for _, c in draws]),
    }


def change(before: list[tuple[str, str]], after: list[tuple[str, str]], groups=None) -> dict:
    """After minus before on the same clips; below zero is an improvement.

    Each resample scores both models on the same draw, which cancels how hard its clips are.
    An interval that excludes zero is a real difference.
    """
    old, new = _counts(before), _counts(after)
    draws = []
    for ids in _resamples(len(before), groups):
        (w0, c0), (w1, c1) = _rates(old, ids), _rates(new, ids)
        draws.append((w1 - w0, c1 - c0))
    everything = range(len(before))
    (w0, c0), (w1, c1) = _rates(old, everything), _rates(new, everything)
    return {
        "wer": round(w1 - w0, 4),
        "wer_ci95": _interval([w for w, _ in draws]),
        "cer": round(c1 - c0, 4),
        "cer_ci95": _interval([c for _, c in draws]),
    }


def fault_codes(text: str) -> set[str]:
    """The fault codes the assistant would act on, "F03" and "F3" being the same one."""
    return {_loose(code) for code in _codes(latin_codes(text))}


def _counts(pairs) -> list[tuple[int, int, int, int]]:
    """Word errors, words, character errors and characters of each clip."""
    return [
        (
            _errors(jiwer.process_words(r, h)),
            len(r.split()),
            _errors(jiwer.process_characters(r, h)),
            len(r),
        )
        for r, h in pairs
    ]


def _errors(m) -> int:
    return m.substitutions + m.deletions + m.insertions


def _rates(counts, ids) -> tuple[float, float]:
    word_errors, words, char_errors, chars = (
        sum(column) for column in zip(*(counts[i] for i in ids), strict=True)
    )
    return word_errors / words, char_errors / chars


def _resamples(n: int, groups: list | None, times: int = 1000):
    rng = random.Random(0)
    if groups is None:
        for _ in range(times):
            yield rng.choices(range(n), k=n)
        return
    members: dict = {}
    for i, group in enumerate(groups):
        members.setdefault(group, []).append(i)
    clusters = list(members.values())
    for _ in range(times):
        yield [i for cluster in rng.choices(clusters, k=len(clusters)) for i in cluster]


def _interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [round(values[25], 4), round(values[974], 4)]
