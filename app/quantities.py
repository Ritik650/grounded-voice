"""Codes and numbers in text: what a technician acts on, so what every check compares."""

from __future__ import annotations

import re
import unicodedata

_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NUMBER_VALUES = {w: i for i, w in enumerate(_UNITS)} | {
    w: 10 * i for i, w in enumerate(_TENS, start=2)
}


# How a code sounds in Hindi and Tamil. A recogniser writes "ई 7" or "ஈ ஏழு" for E7.
_LETTERS = {
    "A": "ए ஏ", "B": "बी பி", "C": "सी சி", "D": "डी டி", "E": "ई ஈ இ", "F": "एफ एफ़ எஃப் எப்",
    "H": "एच எச்", "L": "एल எல்", "S": "एस எஸ்", "U": "यू यु யூ யு",
}  # fmt: skip
_DIGITS = {
    "0": "शून्य ज़ीरो जीरो பூஜ்யம் பூஜ்ஜியம் ஜீரோ", "1": "एक वन ஒன்று ஒன்",
    "2": "दो टू இரண்டு டூ", "3": "तीन थ्री மூன்று த்ரீ", "4": "चार फोर நான்கு ஃபோர்",
    "5": "पांच पाँच फाइव ஐந்து ஃபைவ்", "6": "छह छः छे सिक्स ஆறு சிக்ஸ்", "7": "सात सेवन ஏழு செவன்",
    "8": "आठ एट எட்டு எயிட்", "9": "नौ नाइन ஒன்பது நைன்", "13": "तेरह பதிமூன்று",
    "18": "अठारह अट्ठारह பதினெட்டு", "20": "बीस இருபது", "24": "चौबीस", "26": "छब्बीस",
    "29": "उनतीस उन्तीस", "36": "छत्तीस", "60": "साठ அறுபது",
}  # fmt: skip


def _names(table: dict[str, str]) -> dict[str, str]:
    return {
        unicodedata.normalize("NFC", name): value
        for value, names in table.items()
        for name in names.split()
    }


_LETTER_NAMES, _DIGIT_NAMES = _names(_LETTERS), _names(_DIGITS)
_INDIC = r"\u0900-\u0963\u0966-\u097f\u0b80-\u0bff"
_INDIC_CODE = re.compile(
    rf"(?<![A-Za-z{_INDIC}])({'|'.join(sorted(_LETTER_NAMES, key=len, reverse=True))}|[A-Za-z])"
    # A number in words has to stand apart: "पीछे" (behind) is not P6.
    rf"(?:[\s-]*(?=\d)|[\s-]+)(\d{{1,2}}(?!\d)|(?:(?:{'|'.join(sorted(_DIGIT_NAMES, key=len, reverse=True))})"
    rf"(?![{_INDIC}])\s*){{1,2}})"
)


def latin_codes(text: str) -> str:
    """`text` with codes that are spelled out in Hindi or Tamil written like E7."""

    def latin(match: re.Match) -> str:
        letter, number = match.groups()
        if number[0].isdigit():
            digits, tail = "".join(str(unicodedata.digit(ch)) for ch in number), ""
        else:
            digits = "".join(_DIGIT_NAMES[word] for word in number.split())
            tail = " " if number[-1].isspace() else ""
        return f"{_LETTER_NAMES.get(letter, letter.upper())}{digits}{tail}"

    text = unicodedata.normalize("NFC", text)
    return _INDIC_CODE.sub(latin, text) if re.search(f"[{_INDIC}]", text) else text


def numbers_in(text: str) -> set[str]:
    """Codes and numbers, with spelled-out numbers as digits.

    The prompt asks for speakable prose, so a correct answer says "sixty ohms" where the
    manual says "60 ohms". "One" is skipped: it is a pronoun more often than a quantity.
    """
    text = latin_codes(text)
    text = "".join(str(unicodedata.digit(ch)) if ch.isdigit() else ch for ch in text)
    found = {t.lower() for t in re.findall(r"[A-Za-z]*\d+", text)}
    run: list[str] = []
    # The trailing "" closes a run that reaches the end of the text.
    for word in [*re.findall(r"[a-z]+|[^\sa-z-]", text.lower()), ""]:
        if word in NUMBER_VALUES or word in _SCALES or (word == "and" and run):
            run.append(word)
            continue
        while run and run[-1] == "and":
            run.pop()
        if run and run != ["one"]:
            found |= {str(value) for value in _spoken_values(run)}
        run = []
    return found


_SCALES = {"hundred": 100, "thousand": 1000}


def _spoken_values(words: list[str]) -> list[int]:
    """["five", "hundred", "and", "ten"] -> [510]; ["fifteen", "and", "sixty"] -> [15, 60]."""
    values, total, current, scaled = [], 0, None, False
    for word in words:
        if word in _SCALES:
            total, current, scaled = total + (current or 1) * _SCALES[word], None, True
        elif word != "and":
            value = NUMBER_VALUES[word]
            if current is None:
                current = value
            elif current >= 20 and current % 10 == 0 and value < 10:
                current += value
            else:  # a second number, not a continuation of the first
                values.append(total + current)
                total, current, scaled = 0, value, False
    if current is not None or scaled:
        values.append(total + (current or 0))
    return values
