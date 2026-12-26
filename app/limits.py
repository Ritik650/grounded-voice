"""Question limits for a public demo, where every question spends the owner's hosted quota.

Counts are written to a file after each question. The demo scales to zero, so a count kept
only in memory would start again from nothing several times a day. Visitors are stored as
hashes that change daily, never as addresses.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

log = logging.getLogger(__name__)
INDIA = timezone(timedelta(hours=5, minutes=30))

DAY_FULL = "This demo has answered all the questions it can today. Please come back tomorrow."
VISITOR_FULL = "You have reached today's question limit for this demo. Please come back tomorrow."


class QuestionLimit:
    """0 means no limit, which is the default outside the demo."""

    def __init__(self, per_visitor: int, per_day: int, path: Path):
        self.per_visitor, self.per_day, self.path = per_visitor, per_day, path
        self._lock = Lock()
        self._counts: dict | None = None

    def _today(self) -> dict:
        day = datetime.now(UTC).astimezone(INDIA).date().isoformat()
        if self._counts is None:
            try:
                self._counts = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._counts = {}
        if self._counts.get("day") != day:
            self._counts = {"day": day, "total": 0, "visitors": {}}
        return self._counts

    @staticmethod
    def _key(day: str, visitor: str) -> str:
        return hashlib.sha256(f"{day} {visitor}".encode()).hexdigest()[:16]

    def refusal(self, visitor: str) -> str | None:
        """Why this visitor may not ask now, or None."""
        with self._lock:
            return self._refusal(visitor)

    def _refusal(self, visitor: str) -> str | None:
        today = self._today()
        if self.per_day and today["total"] >= self.per_day:
            return DAY_FULL
        asked = today["visitors"].get(self._key(today["day"], visitor), 0)
        return VISITOR_FULL if self.per_visitor and asked >= self.per_visitor else None

    def spend(self, visitor: str) -> str | None:
        """Count one question, or say why it may not be asked. Writes a file: call in a thread."""
        if not self.per_visitor and not self.per_day:
            return None
        with self._lock:
            if refusal := self._refusal(visitor):
                return refusal
            today = self._today()
            key = self._key(today["day"], visitor)
            today["total"] += 1
            today["visitors"][key] = today["visitors"].get(key, 0) + 1
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(today), encoding="utf-8")
            except OSError as exc:
                log.warning("Question count not saved (%s).", exc)
        return None


def visitor_address(forwarded: str | None, peer: str | None) -> str:
    """The last forwarded address is the one the platform's own proxy added. Any before it
    came from the visitor, who could write anything there. An IPv6 visitor holds a whole /64."""
    address = (forwarded or "").split(",")[-1].strip() or peer or ""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else str(ip)
