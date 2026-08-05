"""Root logging configuration for the whole run (separate from the
per-battle log files written by ResultsStore)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def configure_logging(log_dir: str, level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()

    fmt = logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path / "run.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
