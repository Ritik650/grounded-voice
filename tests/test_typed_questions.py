"""Typed and tapped questions, and what the page is told to show beside each answer.

The agent, the manuals and the socket are real. Speech is not involved, so these run without
downloading a model.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import server
from app.agent import CodeCheck, SessionState
from app.asr import Transcript
from app.config import settings
from app.limits import DAY_FULL, VISITOR_FULL, QuestionLimit, visitor_address
from app.manuals import ManualGraph
from app.pipeline import VoiceAssistant
from app.tts import AudioFrame

from .conftest import wait_until_ready


class _Manuals:
    """The knowledge base's graph, without its embedding models: these questions need no search."""

    def __init__(self):
        self.graph = ManualGraph.from_directory(settings.kb_dir)

    def count(self):
        return len(self.graph.issues)

    def retrieve(self, query, k=None):
        return []

    def similarity(self, query):
        return 0.0

    def vocabulary_hint(self):
        return ""


class _SilentVoice:
    sample_rate = 22_050
    engine = SimpleNamespace(name="silent")

    def stream(self, text):
        yield AudioFrame(b"\0\0" * 100, self.sample_rate)

    def warmup(self):
        pass


class _NoSpeech:
    model_size = "none"

    def transcribe(self, *args, **kwargs):
        pass

    def is_hosted(self, language):
        return False


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "tickets_path", tmp_path / "tickets.jsonl")
    assistant = VoiceAssistant(asr=_NoSpeech(), kb=_Manuals(), tts=_SilentVoice())
    monkeypatch.setattr(server, "get_assistant", lambda: assistant)
    monkeypatch.setattr(server, "UtteranceSegmenter", lambda **_: SimpleNamespace(vad=None))
    with TestClient(server.app) as test_client:
        wait_until_ready(test_client)
        yield test_client


@pytest.fixture
def ws(client):
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()["type"] == "ready"
        yield socket


def _ask(ws, text, **extra):
    """Send a question; return (transcript message, reply messages) for the whole turn."""
    ws.send_text(json.dumps({"type": "text", "text": text, **extra}))
    final, replies = None, []
    while True:
        message = ws.receive()
        if message.get("text") is None:
            continue
        payload = json.loads(message["text"])
        if payload["type"] == "final":
            final = payload
        elif final and payload["type"] == "reply":
            replies.append(payload)
        elif final and payload["type"] == "timings":
            return final, replies


def _steps(code):
    issues = _Manuals().graph.issues.values()
    return next(i.steps for i in issues if i.code == code)


def test_answer_names_the_fault_it_cites(ws):
    final, replies = _ask(ws, "  What does E7 mean on the Daikin?  ")

    assert final["text"] == "What does E7 mean on the Daikin?"
    assert final["language"] == "en"
    assert [f["code"] for f in replies[0]["faults"]] == ["E7"]
    assert replies[0]["links"][0]["url"].startswith("https://")
    assert "faults" not in replies[1], "described once, with the first sentence"


def test_guided_steps_report_their_position(ws):
    _, first = _ask(ws, "Walk me through E7 on the Daikin")
    _, second = _ask(ws, "next")

    position, total = first[0]["step"]
    assert position == 1 and total > 1
    assert second[0]["step"] == [2, total]


def test_a_tap_keeps_the_conversation_in_its_language(ws):
    _ask(ws, "डाइकिन एसी पर E7 ठीक कैसे करें?")
    final, replies = _ask(ws, "next", language="hi")

    assert final["language"] == "hi"
    assert replies[0]["text"].startswith("कुल")


def test_an_unknown_language_is_ignored(ws):
    final, _ = _ask(ws, "What does E7 mean on the Daikin?", language="xx")
    assert final["language"] == "en"


def test_refusal_cites_nothing(ws):
    _, replies = _ask(ws, "What does E99 mean on the Daikin?")

    assert replies[0]["route"] == "refuse"
    assert replies[0]["links"] == [] and not replies[0].get("faults")


def test_choosing_the_device_answers_the_first_question(ws):
    _, asked = _ask(ws, "What does F3 mean?")
    assert sorted(asked[0]["options"]) == ["air conditioner", "washer"]

    _, replies = _ask(ws, "washer")
    assert [f["code"] for f in replies[0]["faults"]] == ["F03"]


def test_a_spoken_f6_is_confirmed_by_tapping_a_code(ws, monkeypatch):
    # Typed, F6 is taken at its word. Here the same words arrive as if they had been heard.
    _, typed = _ask(ws, "F6 का क्या मतलब है?")
    assert [f["code"] for f in typed[0]["faults"]] == ["F06"]

    monkeypatch.setattr(server, "Transcript", lambda *a, typed, **kw: Transcript(*a, **kw))
    _, asked = _ask(ws, "F6 का क्या मतलब है?")
    assert asked[0]["text"].startswith("क्या आपका मतलब F06")
    assert asked[0]["options"] == ["F06", "F60"] and not asked[0]["faults"]

    final, replies = _ask(ws, "F60", language="hi")
    assert final["language"] == "hi"
    assert [f["code"] for f in replies[0]["faults"]] == ["F60"]


def test_a_short_answer_is_heard_in_the_language_of_the_question():
    """Spoken alone, "हाँ" was detected as English and written "Ah"."""
    session = server.Session.__new__(server.Session)
    session.state = SessionState()
    second = 1000 // settings.frame_ms
    assert session._expected_language(second) is None, "nothing was asked"
    session.state.check = CodeCheck("F6 का क्या मतलब है?", "hi", "F6", [])
    assert session._expected_language(second) == "hi"
    assert session._expected_language(4 * second) is None, "long enough to be a new question"
    session.state.check.language = "en"
    assert session._expected_language(second) is None


def test_hush_stops_the_voice_but_keeps_the_place_in_a_guide(ws):
    _ask(ws, "Walk me through E7 on the Daikin")
    ws.send_text(json.dumps({"type": "hush"}))
    _, replies = _ask(ws, "next")
    assert replies[0]["step"][0] == 2


def test_a_cancelled_reply_does_not_leak_into_the_next_one(ws, monkeypatch):
    """Tapping "next" twice quickly: the first reply's thread is still inside the voice when
    the second begins, and must not add its remaining sentences to it."""

    def slow(self, text):
        time.sleep(0.15)
        yield AudioFrame(b"\0\0" * 100, self.sample_rate)

    monkeypatch.setattr(_SilentVoice, "stream", slow)
    ws.send_text(json.dumps({"type": "text", "text": "Walk me through E7 on the Daikin"}))
    while ws.receive().get("bytes") is None:  # the first step has started to speak
        pass
    _, replies = _ask(ws, "next")
    after_echo = [r["text"] for r in replies if r.get("step", [2])[0] == 2]

    first_step, second_step = (s.rstrip(".") for s in _steps("E7")[:2])
    spoken = " ".join(after_echo)
    assert second_step.split(". ")[0] in spoken
    assert not any(sentence in spoken for sentence in first_step.split(". "))


def test_the_page_is_told_which_devices_have_a_manual(client):
    with client.websocket_connect("/ws") as socket:
        devices = socket.receive_json()["devices"]
    assert len(devices) == 3 and any("Daikin" in d for d in devices)


def test_the_routers_own_name_is_not_read_as_a_fault_code():
    link = _Manuals().graph.link
    assert link("The internet light on my Archer C6 is orange").unknown_codes == []
    assert link("What does C6 mean on the Daikin?").unknown_codes == ["C6"]


def test_blank_text_is_ignored(ws):
    ws.send_text(json.dumps({"type": "text", "text": "   "}))
    final, _ = _ask(ws, "What does E7 mean on the Daikin?")
    assert "E7" in final["text"], "the first thing back should be the real question"


# -- the "checking the manual" line ----------------------------------------------------


def _timeline(ws, text):
    """The kinds of message sent for one question, in order, runs of audio merged."""
    ws.send_text(json.dumps({"type": "text", "text": text}))
    kinds = []
    while not kinds or kinds[-1] != "timings":
        message = ws.receive()
        payload = json.loads(message["text"]) if message.get("text") else {"type": "audio"}
        if not kinds or kinds[-1] != payload["type"]:
            kinds.append(payload["type"])
    return kinds, payload


@pytest.fixture
def checking(client):
    voice = server.get_assistant().tts
    voice.checking = {"hi": [AudioFrame(b"\0\0" * 22_050, 22_050)]}
    yield
    del voice.checking


QUESTION = "डाइकिन एसी पर E7 का क्या मतलब है?"


def test_a_slow_answer_is_preceded_by_the_checking_line(checking, ws, monkeypatch):
    plan = VoiceAssistant.plan
    monkeypatch.setattr(VoiceAssistant, "plan", lambda *a, **k: (time.sleep(0.4), plan(*a, **k))[1])
    kinds, timings = _timeline(ws, QUESTION)
    assert kinds[:5] == ["final", "audio_start", "audio", "reply", "audio"]
    assert kinds.count("audio_start") == 1, "a second one would restart the page's audio clock"
    # The line is one second long, so the answer cannot be heard before that.
    assert timings["end_to_end_first_audio"] >= timings["first_sound"] + 1000


def test_an_instant_answer_is_not_held_up(checking, ws):
    kinds, timings = _timeline(ws, QUESTION)
    assert kinds[:4] == ["final", "reply", "audio_start", "audio"]
    assert timings["first_sound"] == timings["end_to_end_first_audio"]


# -- the public demo -------------------------------------------------------------------


def test_the_page_is_served_while_the_models_load(monkeypatch):
    may_load = threading.Event()
    assistant = VoiceAssistant(asr=_NoSpeech(), kb=_Manuals(), tts=_SilentVoice())
    monkeypatch.setattr(server, "get_assistant", lambda: (may_load.wait(10), assistant)[1])
    monkeypatch.setattr(server, "UtteranceSegmenter", lambda **_: SimpleNamespace(vad=None))
    with TestClient(server.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 503
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "warming"
            may_load.set()
            assert ws.receive_json()["type"] == "ready"
            assert _ask(ws, "What does E7 mean on the Daikin?")[1]


def test_questions_are_limited_per_visitor_and_the_reason_is_shown(client, monkeypatch, tmp_path):
    limit = QuestionLimit(per_visitor=1, per_day=2, path=tmp_path / "counts.json")
    monkeypatch.setattr(server.app.state, "limit", limit)

    def ask(address):
        # The first address is what a visitor could forge; the last one is the platform's.
        headers = {"x-forwarded-for": f"9.9.9.9, {address}"}
        with client.websocket_connect("/ws", headers=headers) as ws:
            ws.receive_json()
            ws.send_text(json.dumps({"type": "text", "text": "What does E7 mean?"}))
            return ws.receive_json()

    assert ask("1.1.1.1")["type"] == "final"
    assert ask("1.1.1.1") == {"type": "error", "message": VISITOR_FULL}
    assert ask("2.2.2.2")["type"] == "final"
    assert ask("3.3.3.3") == {"type": "error", "message": DAY_FULL}

    restarted = QuestionLimit(per_visitor=1, per_day=2, path=tmp_path / "counts.json")
    assert restarted.refusal("4.4.4.4") == DAY_FULL, "a restart must not reset the count"
    assert "1.1.1.1" not in (tmp_path / "counts.json").read_text()


def test_an_ipv6_visitor_is_counted_by_network():
    assert visitor_address("2001:db8:1:2::1", None) == visitor_address("2001:db8:1:2::ffff", None)


def test_an_idle_connection_is_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "idle_close_s", 1)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert ws.receive()["type"] == "websocket.close"


def test_the_upload_route_cannot_bypass_the_limits(client, monkeypatch):
    monkeypatch.setattr(settings, "hosted_only", True)
    assert client.post("/chat", files={"file": ("q.wav", b"x")}).status_code == 404
