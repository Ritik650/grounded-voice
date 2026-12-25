"""Offline translation (NLLB-200 distilled 600M, int8, on CTranslate2).

Only the extractive backend needs this. An LLM reads English passages and answers in
Hindi by itself; the extractive backend can only quote, so without translation it could
neither match a Hindi question against English sentences nor answer in Hindi.

It reuses the runtime faster-whisper already brings in, so it adds a model file but no
dependency. The weights are CC-BY-NC-4.0: fine for a demo, not for a paid product.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from .config import settings
from .language import LANGUAGES

log = logging.getLogger(__name__)

MODEL_FILES = ["config.json", "model.bin", "shared_vocabulary.txt", "tokenizer.json"]


class Translator:
    def __init__(self):
        import ctranslate2
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        path = snapshot_download(
            settings.translation_model,
            allow_patterns=MODEL_FILES,
        )
        self._model = ctranslate2.Translator(path, device="cpu", compute_type="int8")
        self._tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")

    def translate(self, text: str, source: str, target: str) -> str:
        if source == target or not text.strip():
            return text
        src, tgt = LANGUAGES[source].nllb, LANGUAGES[target].nllb
        tokens = self._tokenizer.encode(text, add_special_tokens=False).tokens
        result = self._model.translate_batch(
            [[src, *tokens, "</s>"]],
            target_prefix=[[tgt]],
            beam_size=2,
            max_decoding_length=256,
            repetition_penalty=1.1,
        )[0]
        ids = [self._tokenizer.token_to_id(t) for t in result.hypotheses[0][1:]]
        return self._tokenizer.decode([i for i in ids if i is not None]).strip()


@lru_cache(maxsize=1)
def get_translator() -> Translator:
    return Translator()


@lru_cache(maxsize=512)
def translate(text: str, source: str, target: str) -> str:
    """Cached: the same question is translated for retrieval and again for answering."""
    if source == target:
        return text
    return get_translator().translate(text, source, target)
