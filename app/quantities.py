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
    "A": "ए ஏ", "B": "बी பி", "C": "सी சி", "D": "डी டி", "E": "ई इ ஈ இ", "F": "एफ एफ़ எஃப் எப்",
    "H": "एच எச்", "L": "एल எல்", "S": "एस எஸ்", "U": "यू यु யூ யு",
}  # fmt: skip
_DIGITS = {
    "0": "शून्य ज़ीरो जीरो பூஜ்யம் பூஜ்ஜியம் ஜீரோ", "1": "एक वन ஒன்று ஒன்",
    "2": "दो टू இரண்டு டூ", "3": "तीन थ्री மூன்று த்ரீ", "4": "चार फोर फ़ोर நான்கு ஃபோர்",
    "5": "पांच पाँच पाच फाइव फ़ाइव फाईव फ़ाईव ஐந்து ஃபைவ்", "6": "छह छः छे छै सिक्स ஆறு சிக்ஸ்", "7": "सात सेवन ஏழு செவன்",
    "8": "आठ एट ऐट எட்டு எயிட்", "9": "नौ नाइन नाईन ஒன்பது நைன்", "13": "तेरह பதிமூன்று",
    "18": "अठारह अट्ठारह अठारा பதினெட்டு", "20": "बीस இருபது", "24": "चौबीस", "26": "छब्बीस छब्बिस",
    "29": "उनतीस उन्तीस उनत्तीस उन्नतीस", "36": "छत्तीस", "60": "साठ அறுபது",
}  # fmt: skip
# English numbers above nine, as Hindi writes them. All of them, not just those in the manuals.
_TEENS_HI = {
    "10": "टेन", "11": "इलेवन इलेवेन", "12": "ट्वेल्व ट्वैल्व", "13": "थर्टीन", "14": "फोर्टीन",
    "15": "फिफ्टीन", "16": "सिक्सटीन सिक्स्टीन", "17": "सेवेंटीन सेवनटीन सेवेन्टीन", "18": "एटीन एट्टीन ऐटीन",
    "19": "नाइनटीन नाइन्टीन",
}  # fmt: skip
_TENS_HI = {
    "20": "ट्वेंटी ट्वेन्टी ट्वंटी ट्वेंटि", "30": "थर्टी थर्टि", "40": "फोर्टी फॉर्टी", "50": "फिफ्टी",
    "60": "सिक्सटी सिक्स्टी", "70": "सेवेंटी सेवनटी सेवेन्टी", "80": "एटी एट्टी", "90": "नाइनटी नाइन्टी",
}  # fmt: skip


def _names(table: dict[str, str]) -> dict[str, str]:
    return {
        unicodedata.normalize("NFC", name): value
        for value, names in table.items()
        for name in names.split()
    }


_LETTER_NAMES, _DIGIT_NAMES, _TENS_NAMES = _names(_LETTERS), _names(_DIGITS), _names(_TENS_HI)
_DIGIT_NAMES |= _names(_TEENS_HI) | _TENS_NAMES
_INDIC = r"\u0900-\u0963\u0966-\u097f\u0b80-\u0bff"


def _any(names) -> str:
    return "|".join(sorted(names, key=len, reverse=True))


# "ट्वेंटी सिक्स" is 26: a ten and then an English unit, together or apart.
_UNITS_HI = _names({"1-9": "वन टू थ्री फोर फ़ोर फाइव फ़ाइव फाईव फ़ाईव सिक्स सेवन एट ऐट नाइन नाईन"})
_TWENTY_SIX = rf"(?:{_any(_TENS_NAMES)})(?:[\s-]*(?:{_any(_UNITS_HI)}))?(?![{_INDIC}])"
# "ज़ीरो पांच" and "ओ फाइव" are 05. ओ is a zero only here, between a letter and a digit.
_ZERO_NAMES = [n for n, v in _DIGIT_NAMES.items() if v == "0" and n <= "\u097f"] + ["ओ"]
_DIGITS_HI = [n for n, v in _DIGIT_NAMES.items() if len(v) == 1 and n <= "\u097f"]
_ZERO_FIVE = rf"(?:{_any(_ZERO_NAMES)})[\s-]*(?:{_any(_DIGITS_HI)})(?![{_INDIC}])"
_INDIC_CODE = re.compile(
    rf"(?<![A-Za-z{_INDIC}])({_any(_LETTER_NAMES)}|[A-Za-z])"
    # A number in words has to stand apart: "पीछे" (behind) is not P6.
    rf"(?:[\s-]*(?=\d)|[\s-]+)(\d{{1,2}}(?!\d)|{_TWENTY_SIX}|{_ZERO_FIVE}"
    rf"|(?:(?:{_any(_DIGIT_NAMES)})(?![{_INDIC}])\s*){{1,2}})"
)


# The fine-tuned Hindi model often writes a code as one word: "ईसात", "ई-साथ", "एफ़छत्ती". Only
# a whole word that is a letter and a number counts, and some readings are left out:
#   - वन, एट and ऐट, because सीवन is a seam and सीएट a brand of tyre;
#   - F with साथ, which can be a misheard सात (7) or साठ (60).
_JOINED_NUMBERS = {
    name: digits
    for name, digits in _DIGIT_NAMES.items()
    if "\u0900" <= name <= "\u097f" and name not in ("वन", "एट", "ऐट")
} | _names({"7": "साथ", "36": "छत्ती"})
_JOINED_LETTERS = {n: v for n, v in _LETTER_NAMES.items() if "\u0900" <= n <= "\u097f"}

_NUMBER = rf"(\d{{1,2}}(?!\d)|{_TWENTY_SIX}|{_ZERO_FIVE}|(?:{_any(_JOINED_NUMBERS)})(?![{_INDIC}]))"
_JOINED_CODE = re.compile(rf"(?<![A-Za-z{_INDIC}])({_any(_JOINED_LETTERS)})-?(?=\D){_NUMBER}")
# "कोड़ई तीन": the letter has stuck to the word for "code" instead.
_STUCK_CODE = re.compile(rf"(?<=कोड)(\u093c?)({_any(_JOINED_LETTERS)})[\s-]*{_NUMBER}")
# अफ़ is how that model hears F. It is no letter's name, so it needs digits after it.
_HEARD_F = re.compile(rf"(?<![A-Za-z{_INDIC}])अफ\u093c?[\s-]*(?=\d{{1,2}}(?!\d))")
# UA, the one code without a number. Not when another letter or a number follows: "यू ए ई" is
# a country.
_UA = re.compile(
    rf"(?<![A-Za-z{_INDIC}])यू[\s-]*ए(?![{_INDIC}])"
    rf"(?![\s-]*(?:\d|[A-Za-z]\b|(?:{_any(_LETTER_NAMES | _DIGIT_NAMES)})(?![{_INDIC}])))"
)
_NUMBER_VALUES = _DIGIT_NAMES | _JOINED_NUMBERS | {"ओ": "0"}
_NUMBER_WORD = re.compile(_any(_NUMBER_VALUES))


def latin_codes(text: str) -> str:
    """`text` with codes that are spelled out in Hindi or Tamil written like E7."""

    def latin(match: re.Match) -> str:
        letter, number = match.groups()
        if number[0].isdigit():
            digits, tail = _ascii(number), ""
        else:
            digits = _number(number)
            tail = " " if number[-1].isspace() else ""
        return f"{_LETTER_NAMES.get(letter, letter.upper())}{digits}{tail}"

    def joined(match: re.Match) -> str:
        *before, name, number = match.groups()
        letter = _JOINED_LETTERS[name]
        if letter == "F" and number == "साथ":
            return match.group(0)
        code = letter + (_ascii(number) if number[0].isdigit() else _number(number))
        return f"{before[0]} {code}" if before else code

    text = unicodedata.normalize("NFC", text)
    if not re.search(f"[{_INDIC}]", text):
        return text
    text = _STUCK_CODE.sub(joined, _HEARD_F.sub("F", _UA.sub("UA", text)))
    return _INDIC_CODE.sub(latin, _JOINED_CODE.sub(joined, text))


def _number(words: str) -> str:
    """Digits of a number in words: "जीरो तीन" -> "03"; "ट्वेंटी सिक्स" -> "26"."""
    first, *rest = _NUMBER_WORD.findall(words)
    values = [_NUMBER_VALUES[word] for word in (first, *rest)]
    if rest and first in _TENS_NAMES:
        return str(sum(map(int, values)))
    return "".join(values)


def _ascii(digits: str) -> str:
    return "".join(str(unicodedata.digit(ch)) for ch in digits)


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
