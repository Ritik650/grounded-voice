"""The languages the assistant speaks, and everything keyed on them.

Language is decided twice, by different means, and the two must not be confused:

  * from *audio*, by Whisper, to pick the decoding language (app/asr.py);
  * from *text*, by script, everywhere downstream. Whisper writes Hindi in Devanagari
    and Tamil in Tamil script, so once there is a transcript its script is a reliable
    label. Deriving it from the text keeps `language` out of every function signature
    between ASR and TTS, and makes typed questions behave exactly like spoken ones.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .quantities import latin_codes


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    bcp47: str  # Sarvam's language codes
    script: tuple[int, int]  # Unicode block


LANGUAGES = {
    "en": Language("en", "English", "en-IN", (0x0041, 0x007A)),
    "hi": Language("hi", "Hindi", "hi-IN", (0x0900, 0x097F)),
    "ta": Language("ta", "Tamil", "ta-IN", (0x0B80, 0x0BFF)),
}

# Fixed phrases are written by hand, not machine translated: they are the lines spoken
# when something has already gone wrong, which is the worst time to sound garbled.
PHRASES = {
    "no_context": {
        "en": "I don't have that in my knowledge base.",
        "hi": "यह जानकारी मेरे पास नहीं है।",
        "ta": "அந்தத் தகவல் என்னிடம் இல்லை.",
    },
    # Said before an English answer when no language model is configured. Repair steps are
    # never machine-translated offline: a wrong word there can damage a unit or a person.
    "english_only": {
        "en": "Here is what the manual says.",
        "hi": "मैनुअल का जवाब अंग्रेज़ी में है। कृपया इसे स्क्रीन पर पढ़िए।",
        "ta": "கையேட்டின் பதில் ஆங்கிலத்தில் உள்ளது. திரையில் படிக்கவும்.",
    },
    "service_busy": {
        "en": "I could not reach the answering service. Please ask again in a moment.",
        "hi": "अभी जवाब देने वाली सेवा से संपर्क नहीं हो पाया। कृपया थोड़ी देर में फिर पूछिए।",
        "ta": "பதில் சேவையைத் தொடர்புகொள்ள முடியவில்லை. சிறிது நேரம் கழித்து மீண்டும் கேளுங்கள்.",
    },
    # Said at once while a hosted model is still working on the answer.
    "checking": {
        "en": "Checking the manual.",
        "hi": "मैनुअल देख रहा हूँ।",
        "ta": "கையேட்டைப் பார்க்கிறேன்.",
    },
    "clarify": {
        "en": "{code} exists on more than one device. Is it the {names}?",
        "hi": "{code} एक से ज़्यादा डिवाइस पर आता है। आपका डिवाइस कौन सा है, {names}?",
        "ta": "{code} ஒன்றுக்கு மேற்பட்ட சாதனங்களில் உள்ளது. உங்கள் சாதனம் எது, {names}?",
    },
    # Asked when a spoken code sounds like another one. Answered with yes or no, because the
    # recogniser would only mishear the code again.
    "code_check": {
        "en": "Do you mean {code}, {fault}?",
        "hi": "क्या आपका मतलब {code}, {fault} है?",
        "ta": "நீங்கள் சொல்வது {code}, {fault} தானே?",
    },
    "code_unsure": {
        "en": "Then I am not sure which code it is. You can type it, or tell me what the machine is doing.",
        "hi": "तो मुझे पक्का नहीं पता कि कौन सा कोड है। आप कोड टाइप कर सकते हैं, या बताइए कि मशीन में क्या हो रहा है।",
        "ta": "அப்படியானால் எந்தக் குறியீடு என்று எனக்குத் தெரியவில்லை. அதைத் தட்டச்சு செய்யலாம், அல்லது இயந்திரத்தில் என்ன நடக்கிறது என்று சொல்லுங்கள்.",
    },
    "repeat": {
        "en": "Sorry, I didn't catch that. Could you repeat it?",
        "hi": "माफ़ कीजिए, मैं ठीक से सुन नहीं पाया। क्या आप दोबारा बोलेंगे?",
        "ta": "மன்னிக்கவும், சரியாகக் கேட்கவில்லை. மீண்டும் சொல்ல முடியுமா?",
    },
    "photo_question": {
        "en": "What does {code} mean on the {device}?",
        "hi": "{device} पर {code} का क्या मतलब है?",
        "ta": "{device} {code} என்றால் என்ன?",
    },
    "photo_question_no_device": {
        "en": "What does {code} mean?",
        "hi": "{code} का क्या मतलब है?",
        "ta": "{code} என்றால் என்ன?",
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


DEVICE_NAMES = {
    "air conditioner": {"hi": "एसी", "ta": "ஏசி"},
    "washer": {"hi": "वॉशिंग मशीन", "ta": "வாஷிங் மெஷின்"},
    "router": {"hi": "राउटर", "ta": "ரூட்டர்"},
}
# Short names for the faults `code_check` asks about, by hand like the phrases.
FAULT_NAMES = {
    "F06": {"en": "blocked drum", "hi": "ड्रम का अटकना", "ta": "டிரம் அடைப்பு"},
    "F60": {
        "en": "control unit failure",
        "hi": "कंट्रोल यूनिट की ख़राबी",
        "ta": "கண்ட்ரோல் யூனிட் பழுது",
    },
}
# Yes and no, as people say them and as the recognisers write them.
_POLITE = r"(?:(?:जी|जे|oh|um|well|that'?s|that is|it'?s|it is)[\s,]+)?"
_NO = r"no|nope|nah|not|wrong|नहीं|नही|नहिं|नहि|नाई|ना|न|नो|ग़लत|गलत|இல்லை|இல்ல|தவறு|நோ"
_YES = (
    r"yes|yeah|yep|yup|right|correct|ok|okay|sure|haan|han|ha|हाँ|हां|हा|हाँजी|हांजी|जी|यस|येस|सही"
    r"|ठीक है|बिल्कुल|बिलकुल|ஆமாம்|ஆமா|ஆம்|சரி|யெஸ்"
)
# A firm no can start like a yes ("बिल्कुल नहीं", "ok no") or by pointing ("यह नहीं है").
_BEFORE_NO = rf"(?:(?:{_YES}|यह|ये|वो|वह|ठीक|ऐसा|this|that)(?: is|'s)?[\s,]+)+"
_FIRM_NO = rf"{_BEFORE_NO}(?:नहीं|नही|नहिं|नहि|no|not|இல்லை|இல்ல)|சரியில்லை|சரியில்ல"
OR = {"en": " or the ", "hi": " या ", "ta": " அல்லது "}

# The words routing depends on, by hand. This is vocabulary, not translation: it lets the
# rules see "which device" and "which part", and nothing here is ever spoken or shown.
# Stems, because Hindi and Tamil inflect at the end of the word.
GLOSSARY = {
    r"एसी|ए\.? ?सी\b|एयर ?कंडीशनर|एयर ?कंडिशनर|ஏசி|ஏ\.? ?சி\b|ஏர் ?கண்டிஷன": "air conditioner",
    r"व[ॉा]शिंग ?मशीन|कपड़े धोने|வாஷிங் ?மெஷின|வாஷிங் ?மெஷி|சலவை இயந்திர": "washer",
    r"राउटर|रूटर|वाई-?फ़?ाई|वाईफाई|ரூட்டர|ரவுட்டர|வைஃ?பை": "router",
    r"पार्ट|पुर्ज|பாகம|பாகத்த|உதிரி": "part",
    r"क्यों|कारण|वजह|ஏன்|காரண": "why",
    r"स्टेप|चरण|कैसे ठीक|ठीक कैसे|படிப்படி|எப்படி சரி|சரிசெய்வது எப்படி": "steps",
    r"टिकट|शिकायत दर्ज|டிக்கெட|புகார்": "create a ticket",
    r"इंडोर|இன்டோர்|உட்புற": "indoor",
    r"आउटडोर|அவுட்டோர்|வெளிப்புற": "outdoor",
}


def gloss(text: str) -> str:
    """`text` with its codes in Latin letters and English keywords for its routing words."""
    if detect_text_language(text) == "en":
        return text
    text = latin_codes(text)
    words = [
        word
        for pattern, word in GLOSSARY.items()
        if re.search(unicodedata.normalize("NFC", pattern), text)
    ]
    return f"{text} ({', '.join(words)})" if words else text


def yes_or_no(text: str) -> bool | None:
    """How an answer to a yes-or-no question begins, in any language; None if neither way."""
    text = unicodedata.normalize("NFC", text.lower().strip(" .,!?।\"'“”"))
    for words, answer in ((_FIRM_NO, False), (_NO, False), (_YES, True)):
        words = unicodedata.normalize("NFC", words)
        if re.match(rf"{_POLITE}(?:{words})(?=$|[\s.,!?।])", text):
            return answer
    return None


def fault_name(code: str, title: str, language: str) -> str:
    names = FAULT_NAMES.get(code, {})
    return names.get(language) or names.get("en") or f"{title[0].lower()}{title[1:]}"


def device_name(category: str, language: str) -> str:
    return DEVICE_NAMES.get(category, {}).get(language, category)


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
    """Is `text` this phrase, or one sentence of it? Replies are streamed by sentence."""
    text = text.strip()
    return len(text) > 5 and any(text in option for option in PHRASES[key].values())
