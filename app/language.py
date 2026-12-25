"""The languages the assistant speaks, and everything keyed on them.

Language is decided twice, by different means, and the two must not be confused:

  * from *audio*, by Whisper, to pick the decoding language (app/asr.py);
  * from *text*, by script, everywhere downstream. Whisper writes Hindi in Devanagari
    and Tamil in Tamil script, so once there is a transcript its script is a reliable
    label. Deriving it from the text keeps `language` out of every function signature
    between ASR and TTS, and makes typed questions behave exactly like spoken ones.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    bcp47: str  # Sarvam's language codes
    nllb: str  # NLLB-200's language codes
    script: tuple[int, int]  # Unicode block


LANGUAGES = {
    "en": Language("en", "English", "en-IN", "eng_Latn", (0x0041, 0x007A)),
    "hi": Language("hi", "Hindi", "hi-IN", "hin_Deva", (0x0900, 0x097F)),
    "ta": Language("ta", "Tamil", "ta-IN", "tam_Taml", (0x0B80, 0x0BFF)),
}

# Fixed phrases are written by hand, not machine translated: they are the lines spoken
# when something has already gone wrong, which is the worst time to sound garbled.
PHRASES = {
    "no_context": {
        "en": "I don't have that in my knowledge base.",
        "hi": "यह जानकारी मेरे पास नहीं है।",
        "ta": "அந்தத் தகவல் என்னிடம் இல்லை.",
    },
    "repeat": {
        "en": "Sorry, I didn't catch that. Could you repeat it?",
        "hi": "माफ़ कीजिए, मैं ठीक से सुन नहीं पाया। क्या आप दोबारा बोलेंगे?",
        "ta": "மன்னிக்கவும், சரியாகக் கேட்கவில்லை. மீண்டும் சொல்ல முடியுமா?",
    },
    "photo_unclear": {
        "en": "I could not read a fault code in that photo. Please take it closer, or tell me the code.",
        "hi": "मैं उस फ़ोटो में एरर कोड नहीं पढ़ पाया। कृपया पास से फ़ोटो लीजिए, या कोड बताइए।",
        "ta": "அந்தப் புகைப்படத்தில் பிழைக் குறியீட்டைப் படிக்க முடியவில்லை. அருகில் எடுக்கவும், அல்லது குறியீட்டைச் சொல்லுங்கள்.",
    },
    "guide_step": {
        "en": "Step {n} of {total}.",
        "hi": "कुल {total} में से चरण {n}।",
        "ta": "மொத்தம் {total} படிகளில் படி {n}.",
    },
    "guide_prompt": {
        "en": "Say next or repeat.",
        "hi": "अगला या दोहराओ बोलिए।",
        "ta": "அடுத்தது அல்லது மீண்டும் என்று சொல்லுங்கள்.",
    },
    "guide_done": {
        "en": "That was the last step. If the fault is still there, I can create a service ticket.",
        "hi": "यह आख़िरी चरण था। अगर समस्या बनी हुई है, तो मैं सर्विस टिकट बना सकता हूँ।",
        "ta": "இதுவே கடைசி படி. பிரச்சனை தொடர்ந்தால், நான் சேவை டிக்கெட் உருவாக்க முடியும்.",
    },
    "guide_stopped": {
        "en": "Okay, I have stopped the steps.",
        "hi": "ठीक है, मैंने चरण रोक दिए हैं।",
        "ta": "சரி, படிகளை நிறுத்திவிட்டேன்.",
    },
    "ticket_created": {
        "en": "I have created service ticket number {number} for {fault}.",
        "hi": "मैंने {fault} के लिए सर्विस टिकट नंबर {number} बना दिया है।",
        "ta": "{fault} க்கான சேவை டிக்கெட் எண் {number} உருவாக்கப்பட்டது.",
    },
    "ticket_needs_fault": {
        "en": "Which fault is the ticket for? Tell me the error code or the problem first.",
        "hi": "टिकट किस समस्या के लिए है? पहले एरर कोड या समस्या बताइए।",
        "ta": "எந்தப் பிரச்சனைக்கு டிக்கெட் வேண்டும்? முதலில் பிழைக் குறியீட்டைச் சொல்லுங்கள்.",
    },
}


def detect_text_language(text: str) -> str:
    """Language of `text` by script; English when nothing else matches.

    A Hindi sentence full of Latin part numbers is still Hindi, so any non-trivial
    share of an Indic script wins over Latin rather than taking a straight majority.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "en"
    for code, lang in LANGUAGES.items():
        if code == "en":
            continue
        low, high = lang.script
        if sum(low <= ord(ch) <= high for ch in letters) / len(letters) >= 0.2:
            return code
    return "en"


def phrase(key: str, language: str = "en") -> str:
    options = PHRASES[key]
    return options.get(language, options["en"])


def is_phrase(key: str, text: str) -> bool:
    return text.strip() in PHRASES[key].values()
