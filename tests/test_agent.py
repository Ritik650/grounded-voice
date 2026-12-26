from __future__ import annotations

import json
import unicodedata

import pytest

from app import llm
from app.agent import Agent, SessionState, supported
from app.config import settings
from app.language import phrase, yes_or_no
from app.manuals import ManualGraph
from app.quantities import latin_codes, numbers_in
from app.rag import KnowledgeBase


@pytest.fixture(scope="module")
def manuals_kb():
    kb = KnowledgeBase(url=":memory:", collection="test_manuals")
    kb.ingest_directory(settings.kb_dir)
    return kb


@pytest.fixture
def agent(manuals_kb, tmp_path):
    return Agent(manuals_kb, tmp_path / "tickets.jsonl")


@pytest.fixture(scope="module")
def graph():
    return ManualGraph.from_directory(settings.kb_dir)


# -- manuals and graph ------------------------------------------------------------


def test_every_manual_section_is_complete(graph):
    assert len(graph.manuals) == 3
    for issue in graph.issues.values():
        assert issue.meaning, f"{issue.id} is missing a field"


def test_every_code_and_step_cites_a_page_of_the_official_manual(graph):
    for issue in graph.issues.values():
        assert issue.url.startswith("https://") and issue.page > 0, issue.id
        assert len(issue.step_pages) == len(issue.steps), f"{issue.id}: a step has no page"
        assert "[p." not in issue.text and "Page:" not in issue.text
        assert issue.link()["url"].endswith(f"#page={issue.page}")


def test_every_listed_part_is_named_in_its_steps(graph):
    """A part nobody is told to replace is either a typo or a missing step."""
    for issue in graph.issues.values():
        steps = " ".join(issue.steps).lower()
        for part in issue.parts:
            head = part.lower().split()[-1]
            assert head in steps, f"{issue.id}: {part!r} never appears in its steps"


@pytest.mark.parametrize(
    ("text", "codes"),
    [
        ("error E7", ["E7"]),
        ("e seven on the display", ["E7"]),
        ("E-7", ["E7"]),
        ("the washer says F 03", ["F03"]),
        ("wait a 5 minute break", []),
        ("I have 2 units", []),
    ],
)
def test_codes_are_read_the_way_people_say_them(graph, text, codes):
    found = graph.link(text)
    assert [i.code for i in found.issues] + found.unknown_codes == codes


def test_f3_is_ambiguous_until_the_device_is_named(graph):
    assert graph.link("F3 error").ambiguous
    assert [i.code for i in graph.link("F3 on the washing machine").issues] == ["F03"]
    assert [i.code for i in graph.link("F3 on RK18B").issues] == ["F3"]


def test_longer_part_names_win(graph):
    assert graph.link("replace the indoor fan motor").parts == ["indoor fan motor"]


def test_reverse_traversal_collects_every_code(graph):
    codes = {i.code for i in graph.issues_fixed_with("drain pump")}
    assert codes == {"F03", "F18", "F24"}


# -- routing ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "route", "expected"),
    [
        ("What does E7 mean on my Daikin AC?", "lookup", "outdoor fan"),
        ("E7 on an RK18B, which part do I order?", "lookup", "outdoor main PCB"),
        ("What part do E1 and U4 share?", "lookup", "outdoor main PCB"),
        ("F3 error", "clarify", "air conditioner or the washer"),
        ("My Samsung washer shows F3", "refuse", "knowledge base"),
        ("What is E99?", "refuse", "knowledge base"),
        ("Who won the cricket world cup?", "refuse", "knowledge base"),
        ("The washing machine will not drain", "search", "4 minutes"),
        ("Walk me through E7", "guide", "Step 1 of 4"),
    ],
)
def test_routes(agent, question, route, expected):
    plan = agent.plan(question)
    assert plan.route == route
    assert expected in plan.text


def test_follow_up_uses_the_fault_in_focus(agent):
    session = SessionState()
    agent.plan("What does E7 mean on my Daikin?", session)
    assert "outdoor fan motor" in agent.plan("which part do I order?", session).text
    # Without the session the same words have nothing to refer to.
    assert "outdoor fan motor" not in agent.plan("which part do I order?").text


def test_clarification_resumes_the_original_question(agent):
    session = SessionState()
    assert agent.plan("Which part fixes F3?", session).route == "clarify"
    assert "drain pump" in agent.plan("the washing machine", session).text


def test_guided_repair_keeps_its_place(agent):
    session = SessionState()

    def say(text):
        return agent.plan(text, session).text

    assert say("walk me through E7").startswith("Step 1 of 4.")
    assert say("next").startswith("Step 2 of 4.")
    assert say("repeat").startswith("Step 2 of 4.")
    assert say("back").startswith("Step 1 of 4.")
    assert say("back").startswith("Step 1 of 4."), "went before the first step"
    for _ in range(3):
        say("next")
    assert say("next") == phrase("guide_done")
    assert session.step is None


def test_a_question_mid_guide_is_not_mistaken_for_navigation(agent):
    session = SessionState()
    agent.plan("walk me through E7", session)
    assert agent.plan("what happens next if the washer shows F36", session).route == "lookup"


def test_sessions_do_not_share_state(agent):
    first, second = SessionState(), SessionState()
    agent.plan("walk me through E7", first)
    assert second.focus is None and second.step is None


def test_ticket_is_written_with_the_fault(agent):
    session = SessionState()
    agent.plan("What does F03 mean on the washer?", session)
    plan = agent.plan("create a service ticket for it", session)
    assert plan.route == "ticket" and "number 1" in plan.text
    ticket = json.loads(agent.tickets.path.read_text(encoding="utf-8"))
    assert ticket["code"] == "F03" and "Drain pump" in ticket["likely_parts"]


def test_ticket_without_a_fault_asks_instead_of_filing(agent):
    assert agent.plan("create a service ticket").text == phrase("ticket_needs_fault")
    assert not agent.tickets.path.exists()


@pytest.mark.parametrize(
    ("walk", "following"),
    [("E7 के चरण बताओ", "अगला"), ("E7 படிப்படியாக சொல்லுங்கள்", "அடுத்தது")],
)
def test_guided_repair_offline_shows_the_english_step(agent, walk, following):
    """No machine translation of repair steps: the manual's own sentence, word for word."""
    session = SessionState()
    agent.plan(walk, session)
    plan = agent.plan(following, session)
    step = agent.graph.issues["daikin-ftk-b.md#E7"].steps[1]
    assert session.step == 1
    assert phrase("english_only", plan.language).split(".")[0] in plan.text
    assert step in plan.text


def test_guided_step_links_to_its_own_page(agent):
    session = SessionState()
    agent.plan("walk me through F03 on the washer", session)
    pages = [agent.plan("next", session).links[0]["url"].split("=")[-1] for _ in range(3)]
    assert pages == ["23", "23", "42"]


@pytest.mark.parametrize(
    ("question", "code"),
    [("वॉशिंग मशीन में F3 क्या है?", "F03"), ("ஏசியில் F3 என்றால் என்ன?", "F3")],
)
def test_device_names_are_understood_without_a_translator(agent, question, code):
    plan = agent.plan(question)
    assert plan.route == "lookup" and plan.issues[0].endswith(f"#{code}")


def test_short_question_about_an_ordinary_document_is_not_refused(kb, tmp_path):
    """Its similarity is below the floor that guards manual sections."""
    plan = Agent(kb, tmp_path / "t.jsonl").plan("support hours")
    assert plan.route == "search" and plan.reply is None and plan.chunks


class Translator:
    name = "translator"
    reply = ""

    def raw(self, prompt):
        return self.reply


@pytest.fixture
def translator(monkeypatch):
    monkeypatch.setitem(llm.BACKENDS, "translator", Translator)
    llm.get_llm.cache_clear()
    llm.translated.cache_clear()
    yield Translator
    llm.get_llm.cache_clear()
    llm.translated.cache_clear()


def test_translation_is_used_when_its_numbers_match(translator):
    translator.reply = "ड्रेन पंप 15 से 60 ओम होना चाहिए।"
    assert llm.translate("The pump should read 15 to 60 ohms.", "hi", "translator")


@pytest.mark.parametrize("bad", ["ड्रेन पंप 50 से 60 ओम होना चाहिए।", "15 to 60 ohms", ""])
def test_translation_that_changes_a_number_is_discarded(translator, bad):
    translator.reply = bad
    assert llm.translate("The pump should read 15 to 60 ohms.", "hi", "translator") is None


# -- self-check -------------------------------------------------------------------

CONTEXT = "Measure the drain pump. It should read 15 to 60 ohms. Replace the drain pump."


@pytest.mark.parametrize(
    ("sentence", "ok"),
    [
        ("The drain pump should read 15 to 60 ohms.", True),
        ("The drain pump should read fifteen to sixty ohms.", True),
        ("The drain pump should read 90 ohms.", False),
        ("The drain pump should read ninety ohms.", False),
        ("The drain pump should read fifteen hundred ohms.", False),
        ("Replace the one drain pump.", True),
        ("Error E7 means the drain pump failed.", False),
        ("Call your insurance company about the leaking roof.", False),
        ("ड्रेन पंप 15 से 60 ओम होना चाहिए।", True),
        ("ड्रेन पंप 90 ओम होना चाहिए।", False),
        (phrase("no_context", "ta"), True),
    ],
)
def test_supported(sentence, ok):
    assert supported(sentence, CONTEXT) is ok


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("fifteen to sixty ohms", {"15", "60"}),
        ("between fifteen and sixty", {"15", "60"}),
        ("five hundred and ten", {"510"}),
        ("two thousand five hundred", {"2500"}),
        ("twenty-five", {"25"}),
        ("this one", set()),
        ("error E7 after 30 seconds", {"e7", "30"}),
    ],
)
def test_spoken_numbers(text, numbers):
    assert numbers_in(text) == numbers


def test_hallucinated_answer_is_never_spoken(assistant, monkeypatch):
    class Liar:
        name = "liar"
        calls = 0

        def stream(self, question, context, history=None):
            type(self).calls += 1
            yield "The Gigabit plan costs five hundred dollars. "

    monkeypatch.setitem(llm.BACKENDS, "liar", Liar)
    monkeypatch.setattr(assistant, "llm_backend", "liar")
    llm.get_llm.cache_clear()
    spoken = {s for s, _ in assistant.stream_reply("how much is the gigabit plan")}
    assert spoken == {phrase("no_context")}
    assert Liar.calls == 2, "expected one wider retry before refusing"
    llm.get_llm.cache_clear()


# -- a language model wording the graph's answers ------------------------------------


@pytest.fixture
def ask_model(manuals_kb, monkeypatch):
    """Ask about E7 with a hosted model that says `text`, or fails when it is None."""
    from app.metrics import Trace
    from app.pipeline import VoiceAssistant

    def ask(text: str | None) -> str:
        class Model:
            name = "model"

            def stream(self, *args, **kwargs):
                if text is None:
                    raise ConnectionError("429")
                yield text

        monkeypatch.setitem(llm.BACKENDS, "model", Model)
        llm.get_llm.cache_clear()
        va = VoiceAssistant(asr=object(), kb=manuals_kb, tts=object(), llm_backend="model")
        plan = va.plan("What does error E7 mean on a Daikin air conditioner?", Trace())
        assert plan.route == "lookup" and plan.reply is None
        return " ".join(va.sentences(plan, Trace()))

    yield ask
    llm.get_llm.cache_clear()


def test_the_model_words_the_answer(ask_model):
    assert ask_model("It is an outdoor fan motor lock.") == "It is an outdoor fan motor lock."


@pytest.mark.parametrize("said", ["Replace the 900 ohm flux gate.", phrase("no_context"), None])
def test_the_manuals_own_answer_replaces_a_bad_or_failed_one(ask_model, said):
    spoken = ask_model(said)
    assert "flux" not in spoken and "outdoor fan motor lock" in spoken


def test_held_out_template_is_valid(graph):
    from eval.held_out import QUESTIONS, problems

    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 30
    assert problems(lines, set(graph.issues)) == []
    assert problems(['{"id": "a", "question": "q", "gold": ["nope.md#E7"]}'], set(graph.issues))


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("What does error eight sat mean?", "en"),
        ("एसी पर एचात एरर का क्या मतलब है", "hi"),
        ("பிழைக் குறியீடு ஈசவரன் என்றால் என்ன?", "ta"),
    ],
)
def test_a_misheard_code_is_asked_for_again(agent, question, language):
    session = SessionState()
    agent.plan("What does E7 mean on the Daikin?", session)  # must not answer about E7 again
    plan = agent.plan(question, session, language=language)
    assert plan.route == "clarify" and plan.text == phrase("repeat", language)


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("F7 के लिए कौन सा पार्ट चाहिए?", "hi"),
        ("एरर कोड F61 का क्या मतलब है?", "hi"),
        ("वॉशर पर एफ 7 दिख रहा है", "hi"),
        ("F7 के लिए टिकट बनाओ", "hi"),
        ("Create a service ticket for F7", "en"),
        ("F7 on the washer", "en"),
    ],
)
@pytest.mark.parametrize("earlier", [None, "What does E7 mean?", "What does F3 mean?"])
def test_a_code_in_no_manual_is_refused_whatever_was_said_before(
    agent, question, language, earlier
):
    session = SessionState()
    if earlier:
        agent.plan(earlier, session)
    plan = agent.plan(question, session, language=language)
    assert plan.route == "refuse" and plan.text == phrase("no_context", language)
    assert plan.issues == [] and not agent.tickets.path.exists()


def test_repair_steps_are_not_started_for_a_device_nobody_named(agent):
    assert agent.plan("How do I fix a cracked phone screen?").route != "guide"
    assert agent.plan("How do I fix the washer, it will not drain?").route == "guide"


@pytest.mark.parametrize(
    ("heard", "code"),
    [
        ("डायकिन एसी पर ई 7 एरर का क्या मतलब है?", "E7"),
        ("एसी में यू 4 एरर आ रहा है", "U4"),
        ("वॉशर पर एफ 36 दिख रहा है।", "F36"),
        ("वॉशर पर एफ जीरो तीन दिख रहा है", "F03"),
        ("एसी पर ई सेवन एरर", "E7"),
        ("டைகின் ஏசியில் 'ஈ ஏழு பிழை' என்றால் என்ன?", "E7"),
        ("ஏசியில் யூ 4 பிழை காட்டுகிறது.", "U4"),
    ],
)
def test_codes_spelled_out_by_the_recogniser_are_looked_up(agent, heard, code):
    plan = agent.plan(heard)
    assert plan.route == "lookup"
    assert [i.split("#")[1] for i in plan.issues] == [code]


def test_ordinary_hindi_and_tamil_is_not_read_as_codes():
    for text in ("एसी 5 साल पुराना है", "मैं 2 दिन से", "ஏசி 5 ஆண்டுகள்", "दो मिनट रुकिए", "राउटर के पीछे"):
        assert latin_codes(text) == text


def test_a_code_spelled_out_in_an_answer_is_still_checked():
    context = "E8: Input overcurrent. The outdoor unit draws too much current."
    assert supported("ஈ எட்டு பிழை என்பது உள்ளீடு அதிக மின்னோட்டம் ஆகும்.", context)
    assert not supported("ஈ ஏழு பிழை என்பது உள்ளீடு அதிக மின்னோட்டம் ஆகும்.", context)


@pytest.mark.parametrize(
    ("heard", "written"),
    [
        ("डायकिन ऐसी पर ईसात एरर", "डायकिन ऐसी पर E7 एरर"),
        ("एरर कोड ई-साथ का", "एरर कोड E7 का"),
        ("ऐसी में यूचार एरर", "ऐसी में U4 एरर"),
        ("वॉसर पर एफ़छत्ती स्तिखा है", "वॉसर पर F36 स्तिखा है"),
        ("यररकोड़ई तीन का क्या", "यररकोड़ E3 का क्या"),
        ("एरर कोड अफ़ 13 का", "एरर कोड F13 का"),
        ("वॉशर पर एफ़छब्बीस।", "वॉशर पर F26।"),
        ("एफ़ट्वेंटी सिक्स आया", "F26 आया"),
        ("एफट्वेंटीनाइन का", "F29 का"),
    ],
)
def test_codes_the_hindi_model_joins_up_are_read(heard, written):
    assert latin_codes(heard) == unicodedata.normalize("NFC", written)


@pytest.mark.parametrize(
    ("heard", "code"),
    [
        ("एफ ट्वेंटी", "F20"),
        ("एफ ट्वेंटी सिक्स", "F26"),
        ("एफ़ ट्वेन्टी-नाइन", "F29"),
        ("एफ एटीन", "F18"),
        ("एफ थर्टीन", "F13"),
        ("एफ थर्टी सिक्स", "F36"),
        ("एफ सिक्सटी", "F60"),
        ("एफ सिक्स", "F6"),
        ("एफ ज़ीरो फ़ाइव", "F05"),
        ("एफ ज़ीरो फ़ोर", "F04"),
        ("एफ ओ फाईव", "F05"),
        ("एफ ज़ीरो पाच", "F05"),
        ("ई छै", "E6"),
        ("ई ऐट", "E8"),
        ("सी नाईन", "C9"),
        ("एफ ऐटीन", "F18"),
        ("एफ अठारा", "F18"),
        ("एफ छब्बिस", "F26"),
        ("एफ उनत्तीस", "F29"),
        ("एफ उन्नतीस", "F29"),
        ("एफ ट्वेंटी नाईन", "F29"),
        ("इ वन", "E1"),
        ("इ 6", "E6"),
        ("एफ ज़ीरो फाइव", "F05"),
        ("एफज़ीरो पांच", "F05"),
        ("एफ ओ फाइव", "F05"),
        ("एफओ थ्री", "F03"),
        ("यूए", "UA"),
        ("यू ए", "UA"),
        ("यू-ए", "UA"),
    ],
)
def test_codes_said_with_english_numbers_are_read(heard, code):
    assert latin_codes(f"मशीन पर {heard} का मतलब") == f"मशीन पर {code} का मतलब"
    assert latin_codes(f"{heard} एरर") == f"{code} एरर"


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        *((no, False) for no in ("बिल्कुल नहीं", "सही नहीं है", "ok no", "சரி இல்லை", "சரியில்லை")),
        *((no, False) for no in ("यह नहीं है", "ये नहीं", "वो नहीं", "ठीक नहीं है", "ऐसा नहीं है")),
        *((no, False) for no in ("this is not it", "not this", "जी, बिल्कुल नहीं", "Yes, no.")),
        *((yes, True) for yes in ("बिल्कुल", "बिल्कुल सही", "सही है", "ठीक है", "சரி", "ok yes")),
        *((new, None) for new in ("पानी नहीं आ रहा", "ड्रम नहीं घूम रहा", "यह क्या है", "ठीक कैसे करें")),
    ],
)
def test_a_firm_no_is_not_a_yes(text, answer):
    assert yes_or_no(text) is answer


@pytest.mark.parametrize("new", ["पानी नहीं आ रहा", "ड्रम नहीं घूम रहा"])
def test_a_fault_with_no_in_it_is_a_new_question(agent, new):
    session = SessionState()
    _say(agent, session, "F6 का क्या मतलब है?")
    assert _say(agent, session, new).route != "confirm" and session.check is None


@pytest.mark.parametrize(
    "text",
    [
        "यू ए ई में रहता हूँ",
        "यूएई की मशीन",
        "यूएस में",
        "टेन मिनट",
        "ओ पांच लोग",
        "एफ ओ के",
        "जीवन में सीवन और सेवन",
        "अचार बीस लोगों के लिए",
        "सीएट का टायर",
        "सीऐट का टायर",
        "सिर्फ़ 13 दिन",
        "अफ़सोस है",
        "एसी के साथ सात दिन",
        "एकसात यूचारा ईसातवां",  # only whole words
        "एफ़साथ",  # 7 or 60: not for us to guess
        "कोड़ा तीन बार",
    ],
)
def test_ordinary_words_are_not_joined_codes(text):
    assert latin_codes(text) == unicodedata.normalize("NFC", text)


def _say(agent, session, text, language="hi"):
    return agent.plan(text, session, language=language, spoken=True)


F06_HI = "क्या आपका मतलब F06, ड्रम का अटकना है?"
F60_HI = "क्या आपका मतलब F60, कंट्रोल यूनिट की ख़राबी है?"


def test_a_spoken_f6_is_checked_with_yes_or_no(agent):
    plan = _say(agent, SessionState(), "What does F6 mean?", "en")
    assert plan.text == "Do you mean F06, blocked drum?"
    assert plan.route == "confirm" and plan.options == ["F06", "F60"]
    assert plan.issues == [] and plan.links == []


@pytest.mark.parametrize("yes", ["हाँ", "हां जी।", "जी", "yes", "Yes, F06.", "F06"])
def test_yes_answers_the_first_question(agent, yes):
    session = SessionState()
    assert _say(agent, session, "F6 के लिए, कौन सा पार्ट चाहिए?").text == F06_HI
    plan = _say(agent, session, yes)
    assert plan.route == "lookup" and plan.language == "hi"
    assert [i.split("#")[1] for i in plan.issues] == ["F06"]
    assert plan.question == "F06 के लिए, कौन सा पार्ट चाहिए?", "the model must not answer 'yes'"
    assert session.check is None


@pytest.mark.parametrize(
    "no",
    [
        "नहीं",
        "जी नहीं।",
        "no",
        "बिल्कुल नहीं",
        "சரி இல்லை",
        "नहिं",
        "जे नहीं!",
        "नहीं, F6",
        "No, not F06",
        "இல்லை",
    ],
)
def test_no_offers_the_other_code_next(agent, no):
    session = SessionState()
    _say(agent, session, "F6 के लिए कौन सा पार्ट चाहिए?")
    plan = _say(agent, session, no)
    assert plan.text == F60_HI and plan.options == ["F06", "F60"]
    plan = _say(agent, session, "हाँ")
    assert [i.split("#")[1] for i in plan.issues] == ["F60"]


def test_two_noes_never_ask_for_the_code_to_be_said_again(agent):
    session = SessionState()
    for reply in ("F6 का क्या मतलब है?", "नहीं", "नहीं"):
        plan = _say(agent, session, reply)
    assert plan.text == phrase("code_unsure", "hi") and session.check is None


@pytest.mark.parametrize("answer", ["F60", "नहीं, F60", "no F60"])
def test_the_other_code_can_be_named_or_tapped(agent, answer):
    session = SessionState()
    _say(agent, session, "F6 के लिए टिकट बनाओ")
    assert not agent.tickets.path.exists(), "nothing is filed before the answer"
    plan = agent.plan(answer, session, language="hi")
    assert plan.route == "ticket" and "F60" in plan.text


def test_the_code_misheard_again_repeats_the_same_question(agent):
    session = SessionState()
    _say(agent, session, "F6 दिख रहा है")
    assert _say(agent, session, "F6").text == F06_HI
    assert _say(agent, session, "सर्फी").text == F06_HI, "one unclear word is not a new question"


@pytest.mark.parametrize(
    "new", ["डाइकिन पर E7 का क्या मतलब है?", "What does E7 mean?", "नहीं, डाइकिन पर E7 आ रहा है अभी"]
)
def test_a_new_question_drops_the_check(agent, new):
    session = SessionState()
    _say(agent, session, "F6 दिख रहा है")
    plan = _say(agent, session, new)
    assert [i.split("#")[1] for i in plan.issues] == ["E7"] and session.check is None


def test_only_a_doubtful_spoken_code_is_checked(agent):
    typed = agent.plan("What does F6 mean?", SessionState())
    assert [i.split("#")[1] for i in typed.issues] == ["F06"]
    for text in ("What does F06 mean?", "What is the difference between F6 and F60?"):
        assert _say(agent, SessionState(), text, "en").route == "lookup"
    assert _say(agent, SessionState(), "What does E7 mean?", "en").route == "lookup"
    assert _say(agent, SessionState(), "F6 on the Daikin air conditioner", "en").route == "refuse"
    assert _say(agent, SessionState(), "My Samsung washer shows F6", "en").route == "refuse"


def test_the_check_and_its_answer_carry_a_guided_repair(agent):
    session = SessionState()
    _say(agent, session, "Walk me through F6", "en")
    plan = _say(agent, session, "yes", "en")
    assert plan.route == "guide" and plan.step[0] == 1 and session.focus.code == "F06"
