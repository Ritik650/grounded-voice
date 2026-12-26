"""Technician manuals as a knowledge graph.

Each manual in data/kb follows one layout (Device, Models, then a section per fault with
Meaning / Causes / Steps / Parts), so entities and relations are read off the structure
rather than guessed by a model:

    device --covers--> model
    device --reports--> issue --caused_by--> cause
                        issue --fixed_with--> part

An LLM extractor would accept free-form PDFs, but it would also invent edges, and a
wrong issue -> part edge sends a technician out with the wrong part.

What the graph adds over text retrieval is joins. "Which codes can a bad drain pump
cause?" has no passage that answers it: the answer is spread over five sections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import networkx as nx

NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    )
}
# What people call each kind of device, and the word that identifies it in a manual title.
CATEGORIES = {
    "router": r"routers?|wi-?fi|internet|modem|archer|tp-?link",
    "air conditioner": r"air[- ]?con\w*|a\.?c\.?|split unit|daikin|(?:in|out)door (?:unit|fan)",
    "washer": r"wash\w*|laundry|whirlpool|drum",
}
# Brands with no manual here. Without this list "my Samsung washer shows F3" would be
# answered from the Whirlpool manual, confidently and wrongly.
OTHER_BRANDS = (
    r"samsung|lg|bosch|haier|godrej|voltas|panasonic|hitachi|blue star|lloyd|ifb|siemens|"
    r"maytag|electrolux|carrier|mitsubishi|netgear|asus|linksys|d-?link|cisco|jio\w*|airtel"
)
_CODE = re.compile(
    r"\b([A-Za-z])[\s-]?(\d{1,2}|" + "|".join(NUMBER_WORDS) + r")\b|\b(UA|F[dD]L|F[oO][dD])\b"
)
ALIASES = {"FDL": "F29", "FOD": "F18"}


@dataclass
class Issue:
    device: str
    title: str
    code: str | None
    meaning: str = ""
    causes: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    source: str = ""
    text: str = ""
    url: str = ""  # the manufacturer's manual
    page: int = 0  # PDF page describing the fault
    step_pages: list[list[int]] = field(default_factory=list)  # PDF pages behind each step

    @property
    def id(self) -> str:
        return f"{self.source}#{self.code or self.title}"

    def link(self, step: int | None = None) -> dict[str, str]:
        """The official manual, opened at the page behind this fault or one of its steps."""
        page = self.step_pages[step][0] if step is not None else self.page
        return {"label": f"{self.device}, manual page {page}", "url": f"{self.url}#page={page}"}

    @property
    def spoken_name(self) -> str:
        return f"{self.code}, {self.title[0].lower()}{self.title[1:]}" if self.code else self.title


@dataclass
class Manual:
    device: str
    models: list[str]
    source: str
    issues: list[Issue]

    @property
    def category(self) -> str:
        return next((c for c in CATEGORIES if c in self.device.lower()), self.device.lower())


def parse_manual(text: str, source: str) -> Manual | None:
    """None when `text` is an ordinary document rather than a structured manual."""
    device = _field(text, "Device")
    if not device:
        return None
    url = re.search(r"https?://\S+", _field(text, "Source"))
    issues = []
    for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        heading, _, body = section.partition("\n")
        code, sep, title = heading.partition(": ")
        cited = re.findall(r"^\d+\. (.+?) \[p\. ([\d, ]+)\]$", body, flags=re.MULTILINE)
        page = _field(body, "Page")
        # Citations are for people and links. In the embedded text they would only be noise,
        # and a model reading them might say them aloud.
        body = re.sub(r" \[p\. [\d, ]+\]$|^Page: \d+\n", "", body, flags=re.MULTILINE)
        steps = re.findall(r"^\d+\. (.+)$", body, flags=re.MULTILINE)
        issues.append(
            Issue(
                device=device,
                title=(title if sep else heading).strip(),
                code=code.strip() if sep else None,
                meaning=_field(body, "Meaning"),
                causes=_list(_field(body, "Causes")),
                steps=[s.strip() for s in steps],
                parts=_list(_field(body, "Parts")),
                source=source,
                url=url.group(0) if url else "",
                page=int(page or 0),
                step_pages=[[int(p) for p in pages.split(",")] for _, pages in cited],
                text=f"{device}. {heading.strip()}\n{body.strip()}",
            )
        )
    return Manual(device, _list(_field(text, "Models"), ","), source, issues)


def _field(text: str, name: str) -> str:
    match = re.search(rf"^{name}: (.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _list(value: str, separator: str = ";") -> list[str]:
    return [item.strip() for item in value.split(separator) if item.strip()]


@dataclass
class Mentions:
    """Everything in a question that names something in the graph."""

    issues: list[Issue] = field(default_factory=list)
    unknown_codes: list[str] = field(default_factory=list)
    category: str | None = None
    parts: list[str] = field(default_factory=list)
    other_brand: str | None = None

    @property
    def ambiguous(self) -> bool:
        """The same code exists on more than one device (F3 and F03 sound identical)."""
        return len({i.device for i in self.issues}) > 1


class ManualGraph:
    def __init__(self, manuals: list[Manual]):
        self.manuals = manuals
        self.issues = {issue.id: issue for m in manuals for issue in m.issues}
        self.graph = nx.MultiDiGraph()
        for manual in manuals:
            device = ("device", manual.device)
            self.graph.add_node(device, category=manual.category)
            for model in manual.models:
                self.graph.add_edge(device, ("model", model), key="covers")
            for issue in manual.issues:
                node = ("issue", issue.id)
                self.graph.add_edge(device, node, key="reports")
                for cause in issue.causes:
                    self.graph.add_edge(node, ("cause", cause.lower()), key="caused_by")
                for part in issue.parts:
                    self.graph.add_edge(node, ("part", part.lower()), key="fixed_with")

    @classmethod
    def from_directory(cls, directory: Path) -> ManualGraph:
        parsed = (
            parse_manual(p.read_text(encoding="utf-8"), p.name)
            for p in sorted(Path(directory).rglob("*.md"))
        )
        return cls([m for m in parsed if m])

    def _names(self, kind: str) -> list[str]:
        return [name for k, name in self.graph.nodes if k == kind]

    @cached_property
    def _parts_by_length(self) -> list[str]:
        return sorted(self._names("part"), key=len, reverse=True)

    # -- linking text to the graph --------------------------------------------

    def link(self, text: str) -> Mentions:
        found = Mentions()
        lowered = text.lower()
        if brand := re.search(rf"\b({OTHER_BRANDS})\b", lowered):
            found.other_brand = brand.group(1)

        for name, pattern in CATEGORIES.items():
            if re.search(rf"\b(?:{pattern})\b", lowered):
                found.category = name
                break
        compact = re.sub(r"[\s-]", "", text).upper()
        for manual in self.manuals:
            if any(m.replace(" ", "").upper() in compact for m in manual.models):
                found.category = manual.category

        for code in _codes(self._without_models(text)):
            matches = self._issues_for_code(code)
            if found.category:
                matches = [i for i in matches if self.category_of(i) == found.category]
            if matches:
                found.issues.extend(i for i in matches if i not in found.issues)
            else:
                found.unknown_codes.append(code)

        rest = lowered
        for part in self._parts_by_length:
            if re.search(rf"\b{re.escape(part)}s?\b", rest):
                found.parts.append(part)
                rest = rest.replace(part, " ")  # so "indoor fan motor" is not also "fan motor"
        return found

    def _without_models(self, text: str) -> str:
        """The "C6" in "Archer C6" names a router. Read as a fault code, which no router has,
        it would get every question about that router refused."""
        for model in (m for manual in self.manuals for m in manual.models):
            pieces = re.findall(r"[A-Za-z]+|\d+", model)
            text = re.sub(rf"\b{r'[\s-]*'.join(pieces)}\b", " ", text, flags=re.IGNORECASE)
        return text

    def _issues_for_code(self, code: str) -> list[Issue]:
        coded = [i for i in self.issues.values() if i.code]
        exact = [i for i in coded if i.code.upper() == code]
        # "F03" was written with its zero, so it is unambiguous. "F3" is what a recogniser
        # writes for both, so it matches either.
        if len(code) == 3 and exact:
            return exact
        return [i for i in coded if _loose(i.code) == _loose(code)]

    def sound_alikes(self, text: str) -> tuple[str, list[Issue]] | None:
        """A code in `text` that may be a misheard one, and the faults it can stand for.

        A recogniser writes "F six" and "F sixty" both as F6. That matters when one device has
        both F06 and F60. A code written "F06" had its zero heard, so it is not in doubt.
        """
        text = self._without_models(text)
        codes = _codes(text)
        for code in codes:
            if not re.fullmatch(r"[A-Z][1-9]", code):
                continue
            for issue in self.link(text).issues:
                if not issue.code or _loose(issue.code) != code:
                    continue
                for other in self.issues.values():
                    if other.device == issue.device and other.code == f"{code}0":
                        # Someone who names both can tell them apart.
                        return None if other.code in codes else (code, [issue, other])
        return None

    def category_of(self, issue: Issue) -> str:
        return self.graph.nodes[("device", issue.device)]["category"]

    # -- traversals -----------------------------------------------------------

    def issues_fixed_with(self, part: str, category: str | None = None) -> list[Issue]:
        node = ("part", part.lower())
        if node not in self.graph:
            return []
        found = [self.issues[n[1]] for n in self.graph.predecessors(node)]
        return [i for i in found if category in (None, self.category_of(i))]

    def shared_parts(self, issues: list[Issue]) -> list[str]:
        common = set.intersection(*({p.lower() for p in i.parts} for i in issues))
        return [p for p in issues[0].parts if p.lower() in common]


def replace_code(text: str, old: str, new: str) -> str:
    """`text` with the code `old`, however it is spaced, written as `new`."""
    return _CODE.sub(lambda m: new if _codes(m.group(0)) == [old] else m.group(0), text)


def _codes(text: str) -> list[str]:
    codes = []
    for match in _CODE.finditer(text):
        letter, number, named = match.groups()
        if named:
            code = ALIASES.get(named.upper(), named.upper())
        else:
            spaced = re.search(r"\s", match.group(0))
            # "a 5 minute wait" and "I 2" are English, not error codes.
            if letter in "aI" and spaced:
                continue
            digits = str(NUMBER_WORDS.get(number.lower(), number))
            code = f"{letter.upper()}{digits}"
        if code not in codes:
            codes.append(code)
    return codes


def _loose(code: str) -> str:
    match = re.fullmatch(r"([A-Z])0*(\d+)", code.upper())
    return "".join(match.groups()) if match else code.upper()
