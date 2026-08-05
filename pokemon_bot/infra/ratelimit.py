"""Detects Showdown's rate-limit / team-validation popups and imposes a
cooldown before the bot searches or validates again.

poke-env's PSClient logs any `|popup|...` server message as a plain
`logger.warning(...)` call (see poke_env.ps_client.ps_client.PSClient.
_handle_message) with no callback hook. The most reliable, non-invasive way
to react to it without forking poke-env is to attach a logging.Handler to
that same logger and pattern-match the popup text.

The exact wording of Showdown's "you're doing this too fast" popups isn't
part of any stable public contract, so the patterns below are intentionally
broad (case-insensitive, keyword-based) rather than an exact string match.
If Showdown changes its copy, update RATE_LIMIT_PATTERNS / VALIDATION_PATTERNS.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Optional

RATE_LIMIT_PATTERNS = [
    re.compile(r"\btoo (?:many|fast|often)\b", re.I),
    re.compile(r"\brate.?limit", re.I),
    re.compile(r"\b(?:12|twelve)\b.*\bbattles?\b", re.I),
    re.compile(r"\bwait\b.*\b(?:before|until)\b.*\b(?:search|battl|challeng)", re.I),
]

VALIDATION_PATTERNS = [
    re.compile(r"\bvalidat", re.I),
    re.compile(r"\bteam\b.*\b(?:valid|check)", re.I),
]

MINUTES_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*minute", re.I)
SECONDS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*second", re.I)


class RateLimitGuard:
    """Thread-safe cooldown gate. PSClient logs from a background thread
    (poke-env's own event loop thread), while the runner's ladder loop lives
    on the main thread's event loop, so this uses a plain lock rather than
    an asyncio.Event.
    """

    def __init__(self, default_cooldown_seconds: float, logger: Optional[logging.Logger] = None):
        self.default_cooldown_seconds = default_cooldown_seconds
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._trip_count = 0
        self._logger = logger or logging.getLogger("pokemon_bot.ratelimit")

    def trip(self, seconds: Optional[float] = None, reason: str = "") -> None:
        duration = seconds if seconds and seconds > 0 else self.default_cooldown_seconds
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + duration)
            self._trip_count += 1
        self._logger.warning(
            "Rate-limit/validation popup detected (%s); cooling down for %.0fs",
            reason or "unspecified",
            duration,
        )

    def seconds_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._cooldown_until - time.monotonic())

    @property
    def trip_count(self) -> int:
        with self._lock:
            return self._trip_count


def _extract_duration(message: str) -> Optional[float]:
    m = MINUTES_PATTERN.search(message)
    if m:
        return float(m.group(1)) * 60.0
    s = SECONDS_PATTERN.search(message)
    if s:
        return float(s.group(1))
    return None


class PopupWatcherHandler(logging.Handler):
    """logging.Handler that watches for PSClient's "Popup message received"
    warnings and trips the RateLimitGuard on rate-limit or team-validation
    related text.
    """

    def __init__(self, guard: RateLimitGuard):
        super().__init__(level=logging.WARNING)
        self.guard = guard

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - never let logging crash the bot
            return
        if "Popup message received" not in message and "popup" not in message.lower():
            return

        duration = _extract_duration(message)
        if any(p.search(message) for p in RATE_LIMIT_PATTERNS):
            self.guard.trip(duration, reason="battle rate limit")
        elif any(p.search(message) for p in VALIDATION_PATTERNS):
            self.guard.trip(duration, reason="team validation cooldown")


def install_popup_watcher(ps_client_logger: logging.Logger, guard: RateLimitGuard) -> PopupWatcherHandler:
    handler = PopupWatcherHandler(guard)
    ps_client_logger.addHandler(handler)
    return handler
