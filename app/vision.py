"""Photos: read a fault code or model number off a display or rating plate.

The picture is turned into words and handed to the same agent as a spoken question, so a
photo gets clarification, guided repair, tickets and refusals without any code of its own.

Two readers. Gemini, when a key is configured, looks at the whole scene: a blinking orange
light, a seven-segment display. Otherwise local OCR reads printed and on-screen text only.
Neither is trusted with the answer. They name a code, and the code is looked up in the
manuals; one that no manual contains is refused like any other.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from .config import settings
from .language import device_name, phrase
from .llm import GEMINI_HTTP_TIMEOUT_MS, turn_started, within_limits
from .manuals import ManualGraph

log = logging.getLogger(__name__)

MAX_BYTES = 6 * 1024 * 1024
MAX_SIDE = 1600

PROMPT = (
    "A field technician photographed a device. Reply with JSON only: "
    '{"text": "every code, model number and label you can read", '
    '"scene": "one short sentence: which device it is and any fault visible, '
    'such as the colour of a status light"}. '
    "Copy codes exactly. Leave a field empty rather than guessing."
)


@dataclass
class Sighting:
    question: str  # what the agent is asked; empty when nothing useful was visible
    seen: str  # raw reading, shown to the user so a misread is obvious


def read_photo(
    data: bytes, graph: ManualGraph, language: str = "en", started: float | None = None
) -> Sighting:
    """`started`: when the turn began, on time.perf_counter's clock."""
    image = _open(data)
    text = scene = ""
    if settings.gemini_api_key:
        try:
            with turn_started(started or time.perf_counter()):
                text, scene = _gemini(image)
        except Exception as exc:
            log.warning("Gemini vision failed (%s); using local OCR.", type(exc).__name__)
    if not text and not scene:
        text = _ocr(image)
    return _to_question(text, scene, graph, language)


def _to_question(text: str, scene: str, graph: ManualGraph, language: str = "en") -> Sighting:
    # OCR often drops the space in "ERROR E7".
    text = re.sub(r"(error|code|fault)(?=[A-Z]\d)", r"\1 ", text, flags=re.IGNORECASE)
    seen = " ".join(f"{scene} {text}".split())
    found = graph.link(seen)
    if found.other_brand:
        return Sighting(f"{found.other_brand} device: {seen}", seen)
    codes = [i.code for i in found.issues if i.code] or found.unknown_codes
    if codes:
        # Asked in the language of the conversation, because the answer follows the question.
        key = "photo_question" if found.category else "photo_question_no_device"
        device = device_name(found.category, language) if found.category else ""
        return Sighting(phrase(key, language).format(code=codes[0], device=device), seen)
    return Sighting(scene, seen)


def _open(data: bytes):
    from PIL import Image, ImageOps

    if len(data) > MAX_BYTES:
        raise ValueError("The photo is larger than 6 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")  # phones store rotation as a tag
    except Exception as exc:
        raise ValueError("That file is not a readable image.") from exc
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _ocr(image) -> str:
    import numpy as np

    try:
        engine = _ocr_engine()
    except ImportError:  # the hosted-only image leaves it out
        return ""
    lines, _ = engine(np.asarray(image)[:, :, ::-1])
    return " ".join(text for _, text, score in lines or [] if float(score) > 0.5)


def _gemini(image) -> tuple[str, str]:
    from google import genai
    from google.genai import types

    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    # Held in a variable on purpose: a client nobody refers to is closed before it is used.
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"timeout": GEMINI_HTTP_TIMEOUT_MS},
    )

    def read():
        yield client.models.generate_content(
            model=settings.gemini_model,
            contents=[
                types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg"),
                PROMPT,
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

    response = next(within_limits(read))
    body = json.loads(response.text)
    if isinstance(body, list):  # one entry per device, whatever the prompt says
        body = body[0]
    return str(body.get("text", "")), str(body.get("scene", ""))
