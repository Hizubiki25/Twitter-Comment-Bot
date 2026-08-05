"""Jittered exponential backoff for connection/login retries."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger("pokemon_bot.backoff")


def compute_delay(attempt: int, base: float, cap: float) -> float:
    """Full-jitter exponential backoff (AWS-style): uniform(0, min(cap, base * 2**attempt)).
    Full jitter avoids synchronized retry storms if multiple bot instances
    reconnect at once, and it's strictly better than fixed or additive
    jitter for that purpose.
    """
    raw = min(cap, base * (2 ** attempt))
    return random.uniform(0, raw)


async def retry_with_backoff(
    action: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    base_delay: float,
    cap_delay: float,
    what: str = "operation",
) -> T:
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            return await action()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a retry wrapper
            last_exc = exc
            if attempt == max_retries:
                break
            delay = compute_delay(attempt, base_delay, cap_delay)
            logger.warning(
                "%s failed (attempt %d/%d): %s - retrying in %.1fs",
                what,
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
