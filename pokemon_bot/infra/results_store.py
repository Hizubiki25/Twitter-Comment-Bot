"""Win/loss record keeping, per-battle log files, and patch metadata.

All writers are wrapped in an asyncio.Lock because poke-env can run several
battles concurrently (max_concurrent_battles > 1): without the lock, two
battles finishing in the same event-loop tick could race on the same CSV
file and one result would silently overwrite the other on read-modify-write.
"""

from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from pokemon_bot.infra.atomic_io import atomic_append_csv_row, atomic_write_json, atomic_write_text

RESULTS_CSV_FIELDS = [
    "timestamp",
    "battle_tag",
    "format",
    "opponent",
    "result",
    "turns",
    "our_remaining",
    "opp_remaining",
    "epsilon",
    "tera_used",
    "duration_seconds",
]


@dataclass
class BattleLogBuffer:
    """Accumulates compact per-turn reasoning for one battle, then flushes
    it as a single log file. This is the "reasoning compaction" mechanism:
    each turn contributes one short line instead of a raw dump of every
    intermediate score, so multi-hundred-turn stall wars stay readable.
    """

    battle_tag: str
    lines: List[str] = field(default_factory=list)
    verbose_lines: List[str] = field(default_factory=list)
    max_verbose_per_turn: int = 6

    def log_turn(self, turn: int, summary: str, verbose_details: Optional[List[str]] = None) -> None:
        self.lines.append(f"T{turn:>3} | {summary}")
        if verbose_details:
            trimmed = verbose_details[: self.max_verbose_per_turn]
            self.verbose_lines.append(f"--- turn {turn} detail ---")
            self.verbose_lines.extend(f"    {line}" for line in trimmed)

    def log_event(self, text: str) -> None:
        self.lines.append(text)

    def render(self, header: Dict[str, Any]) -> str:
        parts = ["=" * 72, f"Battle {self.battle_tag}"]
        for key, value in header.items():
            parts.append(f"{key}: {value}")
        parts.append("=" * 72)
        parts.extend(self.lines)
        if self.verbose_lines:
            parts.append("-" * 72)
            parts.append("Verbose reasoning (trimmed):")
            parts.extend(self.verbose_lines)
        return "\n".join(parts) + "\n"


class ResultsStore:
    def __init__(self, log_dir: str, results_dir: str):
        self.log_dir = Path(log_dir)
        self.results_dir = Path(results_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._counters = {"wins": 0, "losses": 0, "ties": 0}

    @property
    def csv_path(self) -> Path:
        return self.results_dir / "win_loss.csv"

    @property
    def summary_path(self) -> Path:
        return self.results_dir / "summary.json"

    async def write_battle_log(self, buffer: BattleLogBuffer, header: Dict[str, Any]) -> Path:
        safe_tag = buffer.battle_tag.replace("/", "_")
        path = self.log_dir / f"{safe_tag}.log"
        text = buffer.render(header)
        async with self._lock:
            await asyncio.to_thread(atomic_write_text, path, text)
        return path

    async def record_result(self, row: Dict[str, Any]) -> None:
        async with self._lock:
            if row["result"] == "win":
                self._counters["wins"] += 1
            elif row["result"] == "loss":
                self._counters["losses"] += 1
            else:
                self._counters["ties"] += 1
            await asyncio.to_thread(
                atomic_append_csv_row, self.csv_path, RESULTS_CSV_FIELDS, row
            )
            summary = {
                **self._counters,
                "total": sum(self._counters.values()),
                "win_rate": self._counters["wins"] / max(1, sum(self._counters.values())),
                "last_updated": time.time(),
            }
            await asyncio.to_thread(atomic_write_json, self.summary_path, summary)

    @property
    def counters(self) -> Dict[str, int]:
        return dict(self._counters)


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def write_patch_metadata(results_dir: str, config_dict: Dict[str, Any]) -> Path:
    """Stamps every run's output directory with enough metadata to explain,
    months later, exactly what code/config produced these logs and weights.
    """
    import poke_env

    safe_config = dict(config_dict)
    safe_config.pop("password", None)

    metadata = {
        "generated_at": time.time(),
        "bot_version": _bot_version(),
        "poke_env_version": getattr(poke_env, "__version__", "unknown"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "config": safe_config,
    }
    path = Path(results_dir) / "patch_metadata.json"
    atomic_write_json(path, metadata)
    return path


def _bot_version() -> str:
    from pokemon_bot import __version__

    return __version__
