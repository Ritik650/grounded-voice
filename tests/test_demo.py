"""The recording behind the published demo is complete, and matches the page that plays it."""

from __future__ import annotations

import json
import re

import pytest

from app.config import ROOT
from scripts.record_demo import BUTTONS, QUESTIONS

DEMO = ROOT / "demo"


@pytest.fixture(scope="module")
def recording():
    return json.loads((DEMO / "recording.json").read_text("utf-8"))


def test_every_question_is_recorded_and_every_button_leads_somewhere(recording):
    assert [q["turn"] for q in recording["questions"]] == list(QUESTIONS)
    turns = recording["turns"]
    for id, turn in turns.items():
        assert set(turn.get("next", {}).values()) <= set(turns), id
        kinds = [e["type"] for _, e in turn["events"] if isinstance(e, dict)]
        assert "reply" in kinds and kinds[-1] == "timings" and "error" not in kinds, id
        reply = next(e for _, e in turn["events"] if isinstance(e, dict) and e["type"] == "reply")
        steps, part, ticket = BUTTONS[QUESTIONS[id.split("/")[0]][0]]
        if step := reply.get("step"):
            shown = {"repeat", "next"} | ({"back"} if step[0] > 1 else set())
        elif id.endswith("/done"):
            shown = {ticket}
        elif len(reply.get("faults") or []) == 1 and reply["route"] != "ticket":
            shown = {steps, part, ticket}
        else:
            shown = set()
        assert set(turn.get("next", {})) == shown, id


def test_sound_files_are_all_there_and_the_site_stays_small(recording):
    named = {t[k] for t in recording["turns"].values() for k in ("audio", "question") if k in t}
    assert named == {f.name for f in DEMO.glob("*.mp3")}
    assert all("question" in recording["turns"][id] for id in QUESTIONS)
    site = [*DEMO.iterdir(), *(ROOT / "frontend").rglob("*")]
    assert sum(f.stat().st_size for f in site if f.is_file()) < 10_000_000


def test_the_recorder_presses_the_buttons_the_page_shows():
    page = (ROOT / "frontend" / "index.html").read_text("utf-8")
    for language, asked in BUTTONS.items():
        line = re.search(rf"^  {language}: (\[\[.*\]\]),$", page, re.MULTILINE)
        assert tuple(text for _, text in json.loads(line[1])) == asked


def test_only_the_recording_plays_through_the_silent_switch():
    assert 'audioSession.type = "playback"' in (ROOT / "frontend/replay.js").read_text("utf-8")
    assert "audioSession" not in (ROOT / "frontend/index.html").read_text("utf-8")
