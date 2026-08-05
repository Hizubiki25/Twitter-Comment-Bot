"""Heartbeat monitor, per-battle watchdog, and turn latency/cache stats.

The battle watchdog is not just a log line: if a battle genuinely stalls
(no turn progress for `battle_watchdog_seconds`), it sends `/forfeit` to
that battle's room. This is a deliberate, bounded, self-inflicted loss
rather than letting the whole run hang indefinitely on one wedged battle.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

logger = logging.getLogger("pokemon_bot.watchdog")


@dataclass
class TurnStats:
    """Per-decision latency + evaluation-cache stats, surfaced in logs so a
    slowdown (e.g. a pathological damage-calc cache miss storm) is visible.
    """

    turn_latencies_ms: list = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0

    def record_latency(self, seconds: float) -> None:
        self.turn_latencies_ms.append(seconds * 1000.0)

    def record_cache(self, hit: bool) -> None:
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return sum(self.turn_latencies_ms) / len(self.turn_latencies_ms) if self.turn_latencies_ms else 0.0

    def summary(self) -> str:
        return (
            f"avg_turn_latency={self.avg_latency_ms:.1f}ms "
            f"n_turns={len(self.turn_latencies_ms)} "
            f"cache_hit_rate={self.cache_hit_rate:.0%}"
        )


class BattleWatchdogRegistry:
    """Tracks last-activity time per battle and force-forfeits any battle
    that stalls past the configured timeout.
    """

    def __init__(self, timeout_seconds: float, send_message):
        self.timeout_seconds = timeout_seconds
        self._send_message = send_message  # async callable(message, room)
        self._last_activity: Dict[str, float] = {}
        self._task: Optional[asyncio.Task] = None
        self._forfeited: set = set()

    def touch(self, battle_tag: str) -> None:
        self._last_activity[battle_tag] = time.monotonic()

    def forget(self, battle_tag: str) -> None:
        self._last_activity.pop(battle_tag, None)
        self._forfeited.discard(battle_tag)

    async def _sweep_loop(self, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            for battle_tag, last_seen in list(self._last_activity.items()):
                if battle_tag in self._forfeited:
                    continue
                stalled_for = now - last_seen
                if stalled_for > self.timeout_seconds:
                    logger.critical(
                        "Battle %s stalled for %.0fs (limit %.0fs) - forfeiting to unblock the run",
                        battle_tag,
                        stalled_for,
                        self.timeout_seconds,
                    )
                    self._forfeited.add(battle_tag)
                    try:
                        await self._send_message("/forfeit", battle_tag)
                    except Exception:
                        logger.exception("Failed to send /forfeit for stalled battle %s", battle_tag)

    def start(self, interval: float = 10.0) -> None:
        if self._task is None:
            self._task = asyncio.ensure_future(self._sweep_loop(interval))

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None


class Heartbeat:
    """Periodically logs that the process is alive and making progress,
    so a silently-hung run is obvious in the logs/terminal rather than
    indistinguishable from "still thinking".
    """

    def __init__(self, interval_seconds: float, status_fn):
        self.interval_seconds = interval_seconds
        self._status_fn = status_fn  # callable() -> str
        self._task: Optional[asyncio.Task] = None
        self._start_time = time.monotonic()

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self.interval_seconds)
            uptime = time.monotonic() - self._start_time
            try:
                status = self._status_fn()
            except Exception:
                status = "<status unavailable>"
            logger.info("heartbeat: uptime=%.0fs %s", uptime, status)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.ensure_future(self._loop())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None
