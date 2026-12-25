"""Batched Whisper decoding, for evaluation only.

The assistant decodes one utterance at a time; scoring thousands of clips that way takes
hours. This runs the same model, language choice and greedy decode over a batch. The one
difference is that Whisper's rare temperature retries are not applied, so latency is never
reported from here.
"""

from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.transcribe import get_suppressed_tokens

from app.asr import ASR
from app.config import settings


def transcribe_batch(asr: ASR, clips: list[np.ndarray], batch: int = 8) -> list[tuple[str, str]]:
    """(text, detected language) per clip."""
    whisper = asr.model
    # Similar lengths together: a batch runs as long as its longest member.
    order = sorted(range(len(clips)), key=lambda i: len(clips[i]))
    results: dict[int, tuple[str, str]] = {}
    tokenizers = {
        code: Tokenizer(whisper.hf_tokenizer, asr.multilingual, task="transcribe", language=code)
        for code in settings.languages
    }
    suppress = get_suppressed_tokens(tokenizers["en"], [-1])
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        features = np.stack(
            [pad_or_trim(whisper.feature_extractor(clips[i])[..., :-1]) for i in ids]
        )
        encoded = WhisperModel.encode(whisper, features)  # skip the one-clip cache
        languages = [] if asr.multilingual else ["en"] * len(ids)
        for ranked in whisper.model.detect_language(encoded) if asr.multilingual else ():
            probs = {token[2:-2]: p for token, p in ranked}
            languages.append(max(settings.languages, key=lambda code: probs.get(code, 0)))
        prompts = [
            whisper.get_prompt(tokenizers[code], [], without_timestamps=True) for code in languages
        ]
        outputs = whisper.model.generate(
            encoded, prompts, beam_size=1, max_length=448, suppress_tokens=suppress
        )
        for i, code, output in zip(ids, languages, outputs, strict=True):
            results[i] = (tokenizers[code].decode(output.sequences_ids[0]).strip(), code)
    return [results[i] for i in range(len(clips))]
