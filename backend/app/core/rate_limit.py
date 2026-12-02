"""In-process sliding-window limiter for failed login attempts.

RoadGuard runs as a single API process on one host, so per-process state is sufficient.
Failures are tracked per (client IP, e-mail) and per client IP to slow credential stuffing.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class LoginRateLimiter:
    def __init__(
        self,
        *,
        max_failures: int = 5,
        window_seconds: float = 900.0,
        max_failures_per_ip: int = 30,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_failures = max_failures
        self._max_per_ip = max_failures_per_ip
        self._window = window_seconds
        self._clock = clock
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _keys(ip: str, email: str) -> tuple[str, str]:
        return f"pair:{ip}|{email.strip().lower()}", f"ip:{ip}"

    def _prune(self, key: str, now: float) -> deque[float]:
        bucket = self._failures.get(key)
        if bucket is None:
            return deque()
        while bucket and now - bucket[0] > self._window:
            bucket.popleft()
        if not bucket:
            self._failures.pop(key, None)
        return bucket

    def retry_after(self, ip: str, email: str) -> int | None:
        """Seconds until another attempt is allowed, or None when not blocked."""
        now = self._clock()
        pair_key, ip_key = self._keys(ip, email)
        with self._lock:
            waits = []
            for key, limit in ((pair_key, self._max_failures), (ip_key, self._max_per_ip)):
                bucket = self._prune(key, now)
                if len(bucket) >= limit:
                    waits.append(self._window - (now - bucket[0]))
        return max(1, int(max(waits)) + 1) if waits else None

    def record_failure(self, ip: str, email: str) -> None:
        now = self._clock()
        with self._lock:
            for key in self._keys(ip, email):
                self._failures.setdefault(key, deque()).append(now)

    def reset(self, ip: str, email: str) -> None:
        pair_key, _ = self._keys(ip, email)
        with self._lock:
            self._failures.pop(pair_key, None)
