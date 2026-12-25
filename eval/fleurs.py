"""FLEURS test-set loader (English, Hindi, Tamil).

The archives are 250-400 MB each and an evaluation needs ~100 clips, so this streams
the tarball and hangs up once it has enough. Archive order is hash order, not speaker
or topic order, so "the first N clips" is a fixed, arbitrary sample -- the same N for
everyone who runs it.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

from app.config import ROOT

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
FLEURS_DIR = ROOT / "data" / "eval" / "fleurs"
CONFIGS = {"en": "en_us", "hi": "hi_in", "ta": "ta_in"}


def load(language: str, limit: int = 100, split: str = "test") -> list[tuple[Path, str]]:
    """(wav path, reference transcript) pairs, in archive order."""
    config = CONFIGS[language]
    folder = FLEURS_DIR / config / split
    order = folder / f"order-{limit}.txt"
    transcripts = folder / "transcripts.tsv"
    if not order.exists():
        _download(config, split, folder, limit)

    refs = {}
    for line in transcripts.read_text(encoding="utf-8").splitlines():
        # id, filename, raw transcription, normalised transcription, ...
        fields = line.split("\t")
        if len(fields) > 3:
            refs[fields[1]] = fields[3]
    names = order.read_text(encoding="utf-8").split()
    return [(folder / n, refs[n]) for n in names if n in refs]


def _download(config: str, split: str, folder: Path, limit: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(  # noqa: S310 - fixed, hard-coded host
        f"{BASE}/{config}/{split}.tsv", folder / "transcripts.tsv"
    )
    names: list[str] = []
    with (
        urllib.request.urlopen(f"{BASE}/{config}/audio/{split}.tar.gz") as response,  # noqa: S310
        tarfile.open(fileobj=response, mode="r|gz") as tar,
    ):
        for member in tar:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            # Only the basename is used, so a hostile member path cannot escape.
            name = Path(member.name).name
            (folder / name).write_bytes(tar.extractfile(member).read())
            names.append(name)
            if len(names) >= limit:
                break
    # Written last: its presence means the download finished.
    (folder / f"order-{limit}.txt").write_text("\n".join(names), encoding="utf-8")
