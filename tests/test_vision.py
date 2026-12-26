from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.language import detect_text_language, gloss
from app.manuals import ManualGraph
from app.vision import _to_question, read_photo


@pytest.fixture(scope="module")
def graph():
    return ManualGraph.from_directory(settings.kb_dir)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")


def photo(*lines: str, angle: float = 0) -> bytes:
    image = Image.new("RGB", (900, 500), (25, 30, 35))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((80, 60 + 150 * i), line, fill=(240, 240, 230), font=ImageFont.load_default(90))
    buffer = io.BytesIO()
    image.rotate(angle, fillcolor=(25, 30, 35)).save(buffer, "JPEG", quality=70)
    return buffer.getvalue()


def test_code_and_model_are_read_from_a_label(graph):
    sighting = read_photo(photo("WFW5090GW", "F03"), graph)
    assert "F03" in sighting.question and "washer" in sighting.question


def test_slightly_tilted_photo_still_reads(graph):
    assert "E7" in read_photo(photo("DAIKIN", "ERROR E7", angle=4), graph).question


def test_blank_photo_asks_nothing(graph):
    assert read_photo(photo(), graph).question == ""


def test_unknown_brand_and_code_stay_refusable(graph):
    assert graph.link(_to_question("SAMSUNG 4C", "", graph).question).other_brand == "samsung"
    assert graph.link(_to_question("ERROR E99", "", graph).question).unknown_codes == ["E99"]


@pytest.mark.parametrize("data", [b"", b"not an image", b"\xff\xd8\xff" + b"0" * 50])
def test_bad_uploads_are_rejected_cleanly(graph, data):
    with pytest.raises(ValueError):
        read_photo(data, graph)


def test_oversized_upload_is_rejected_before_decoding(graph):
    with pytest.raises(ValueError, match="6 MB"):
        read_photo(b"0" * (7 * 1024 * 1024), graph)


def test_photo_turn_over_the_websocket(assistant, graph, monkeypatch):
    from fastapi.testclient import TestClient

    from app import server

    from .conftest import wait_until_ready
    from .test_server import _drain

    monkeypatch.setattr(server, "get_assistant", lambda: assistant)
    monkeypatch.setattr(assistant.kb, "graph", graph)
    with TestClient(server.app) as client:
        wait_until_ready(client)
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "ready"
            encoded = base64.b64encode(photo("WFW5090GW", "F03")).decode()
            ws.send_json({"type": "image", "data": encoded})
            events = _drain(ws)
            ws.send_json({"type": "image", "data": "@@@"})
            assert _drain(ws)[-1][0] == "error", "a bad upload must not close the session"
    reply = next(e for kind, e in events if kind == "reply")
    assert "F03" in reply["text"] and reply["route"] == "lookup"


@pytest.mark.parametrize("wrap", [lambda body: body, lambda body: [body]])
def test_gemini_reading_survives_a_closed_client_and_a_list(graph, monkeypatch, wrap):
    """Both happened against the live service: the client was collected, and so closed,
    before its request was sent, and the reply came back as a one-item list."""
    genai = pytest.importorskip("google.genai")
    closed = []

    class Client:
        def __init__(self, **options):
            self.models = Models()

        def __del__(self):
            closed.append(True)

    class Models:
        def generate_content(self, **kwargs):
            assert not closed, "the client was closed before the request"
            body = {"text": "DAIKIN U4", "scene": "An air conditioner display."}
            return type("Response", (), {"text": json.dumps(wrap(body))})

    monkeypatch.setattr(genai, "Client", Client)
    monkeypatch.setattr(settings, "gemini_api_key", "test")
    image = Image.new("RGB", (64, 64))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    assert "U4" in read_photo(buffer.getvalue(), graph).question


@pytest.mark.parametrize("language", ["en", "hi", "ta"])
def test_photo_is_asked_about_in_the_conversations_language(graph, language):
    question = _to_question("DAIKIN ERROR U4", "", graph, language).question
    assert detect_text_language(question) == language
    found = graph.link(gloss(question))
    assert [i.code for i in found.issues] == ["U4"] and found.category == "air conditioner"
