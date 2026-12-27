"""Who may ask how much, for a server that strangers can reach."""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Lock

HOUR, DAY = 3600, 86400


@dataclass(frozen=True)
class Access:
    """The defaults are for a server that only its owner can reach."""

    demo: bool = False  # CITED_DEMO=1: visitors also see rejected drafts, and review only what they asked themselves
    per_hour: int = 0  # CITED_PER_HOUR: questions of one visitor, 0 for no limit
    per_day: int = 0  # CITED_PER_DAY: questions of everybody together
    key_header: str = ""  # CITED_KEY_HEADER: the request header in which a platform hands over a key for the model

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Access:
        return cls(
            demo=env.get("CITED_DEMO") == "1",
            per_hour=int(env.get("CITED_PER_HOUR", "0")),
            per_day=int(env.get("CITED_PER_DAY", "0")),
            key_header=env.get("CITED_KEY_HEADER", ""),
        )


class Allowance:
    """Counts the questions of the last day in memory. Nothing about a visitor is written down."""

    def __init__(self, per_hour: int, per_day: int, clock: Callable[[], float] = time.monotonic):
        self.per_hour, self.per_day = per_hour, per_day
        self._clock = clock
        self._taken: deque[tuple[float, str]] = deque()
        self._lock = Lock()

    def take(self, visitor: str) -> bool:
        with self._lock:
            now = self._clock()
            while self._taken and self._taken[0][0] <= now - DAY:
                self._taken.popleft()
            lately = sum(who == visitor and at > now - HOUR for at, who in self._taken)
            if (self.per_day and len(self._taken) >= self.per_day) or (self.per_hour and lately >= self.per_hour):
                return False
            if self.per_day or self.per_hour:
                self._taken.append((now, visitor))
            return True
