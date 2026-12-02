"""Unit tests for the sliding-window login limiter."""

from app.core.rate_limit import LoginRateLimiter


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_pair_lockout_expires_after_window_and_resets_on_success() -> None:
    clock = _Clock()
    limiter = LoginRateLimiter(max_failures=2, window_seconds=60, clock=clock)
    assert limiter.retry_after("1.1.1.1", "a@x.org") is None
    limiter.record_failure("1.1.1.1", "A@x.org ")
    limiter.record_failure("1.1.1.1", "a@x.org")
    wait = limiter.retry_after("1.1.1.1", "a@x.org")
    assert wait is not None and 1 <= wait <= 61
    assert limiter.retry_after("2.2.2.2", "a@x.org") is None
    clock.now += 61
    assert limiter.retry_after("1.1.1.1", "a@x.org") is None
    limiter.record_failure("1.1.1.1", "a@x.org")
    limiter.reset("1.1.1.1", "a@x.org")
    limiter.record_failure("1.1.1.1", "a@x.org")
    assert limiter.retry_after("1.1.1.1", "a@x.org") is None


def test_ip_wide_limit_blocks_credential_stuffing() -> None:
    limiter = LoginRateLimiter(max_failures=100, max_failures_per_ip=3, window_seconds=60)
    for i in range(3):
        limiter.record_failure("9.9.9.9", f"user{i}@x.org")
    assert limiter.retry_after("9.9.9.9", "fresh@x.org") is not None
