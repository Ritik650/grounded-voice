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


def numbers_in(text: str) -> set[str]:
    """Codes and numbers, with spelled-out numbers as digits.

    The prompt asks for speakable prose, so a correct answer says "sixty ohms" where the
    manual says "60 ohms". "One" is skipped: it is a pronoun more often than a quantity.
    """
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
