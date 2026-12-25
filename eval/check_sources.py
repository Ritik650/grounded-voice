"""Check every page citation in data/kb against the manufacturers' own PDFs.

    pip install pypdfium2
    python -m eval.check_sources                 # downloads the manuals to data/eval/manuals

For each fault: its code (or, for the router, its topic) must be on the cited page, and each
number in a step must be on a page that step cites. That catches wrong pages and wrong
values. It cannot tell whether a sentence restates the manual fairly; that was done by hand.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT, settings
from app.manuals import Issue, ManualGraph

FOLDER = ROOT / "data" / "eval" / "manuals"
# Router sections have titles of ours, not codes. This is what the manual calls them.
TOPICS = {
    "Orange internet light": "Orange On",
    "Internet light is off": "unplugged",
    "Power light is flashing": "starting up or the firmware",
    "Power light is off": "Power is off",
    "WiFi network not visible": "hided",
    "Forgotten WiFi password": "forget my wireless password",
    "Factory reset": "Reset button",
}


@cache
def pages(url: str, source: str) -> list[str]:
    import pypdfium2

    path = FOLDER / f"{source}.pdf"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
        with urllib.request.urlopen(request) as response:  # noqa: S310 - our own KB files
            path.write_bytes(response.read())
    document = pypdfium2.PdfDocument(path)
    return [" ".join(page.get_textpage().get_text_bounded().split()) for page in document]


def problems(issue: Issue) -> list[str]:
    text = pages(issue.url, issue.source)
    found = []
    if issue.page > len(text):
        return [f"page {issue.page} does not exist"]
    needle = issue.code or TOPICS[issue.title]
    if needle not in text[issue.page - 1]:
        found.append(f"{needle!r} is not on page {issue.page}")
    for n, (step, cited) in enumerate(zip(issue.steps, issue.step_pages, strict=True), 1):
        have = " ".join(text[p - 1] for p in cited)
        have = have.replace("1.1k", "1100").replace("2.4G", "2.4").replace("5G", "5")
        numbers = set(re.findall(r"\d+", have))
        missing = set(re.findall(r"(?<![A-Z\d])\d+", step)) - numbers
        if missing:
            found.append(f"step {n}: {sorted(missing)} not on page {cited}")
    return found


def main() -> int:
    graph = ManualGraph.from_directory(settings.kb_dir)
    bad = 0
    for issue in graph.issues.values():
        for problem in problems(issue):
            bad += 1
            print(f"{issue.id}: {problem}")
    steps = sum(len(i.steps) for i in graph.issues.values())
    print(f"{len(graph.issues)} faults and {steps} steps checked, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
