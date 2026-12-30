"""Protection for a public demo: requests per visitor and language model calls per day.

Counts live in memory, so they reset when the server restarts. Always set a spending limit
with your language model provider as well.
"""

import time
from collections import OrderedDict, deque
from datetime import UTC, datetime
from threading import Lock


class RateLimiter:
    def __init__(self, limit: int, window: float = 60.0, max_visitors: int = 10_000):
        self.limit, self.window, self.max_visitors = limit, window, max_visitors
        self.hits: OrderedDict[str, deque[float]] = OrderedDict()
        self.lock = Lock()

    def retry_after(self, visitor: str, now: float | None = None) -> float | None:
        """Record a request. Return None if allowed, or the seconds to wait."""
        now = time.monotonic() if now is None else now
        with self.lock:
            hits = self.hits.setdefault(visitor, deque())
            self.hits.move_to_end(visitor)
            while len(self.hits) > self.max_visitors:
                self.hits.popitem(last=False)
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return self.window - (now - hits[0])
            hits.append(now)
            return None


class DailyBudget:
    def __init__(self, limit: int):
        self.limit, self.day, self.used = limit, "", 0
        self.lock = Lock()

    def take(self) -> bool:
        today = datetime.now(UTC).date().isoformat()
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True
