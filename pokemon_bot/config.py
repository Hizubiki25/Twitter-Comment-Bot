"""Configuration schema, defaults, and config-file/CLI-flag merging.

CLI flags always win over a config file, which always wins over the
built-in defaults declared on ``BotConfig``.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml  # optional; falls back to JSON-only if missing
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class BotConfig:
    # --- Account / connection ---
    username: Optional[str] = None
    password: Optional[str] = None
    avatar: Optional[str] = None
    server: str = "showdown"  # "showdown" | "localhost" | a raw websocket URL
    websocket_url: Optional[str] = None
    authentication_url: Optional[str] = None

    # --- Battle session ---
    battle_format: str = "gen9ou"
    n_battles: int = 10
    mode: str = "ladder"  # "ladder" | "challenge" | "accept"
    challenge_target: Optional[str] = None
    max_concurrent_battles: int = 1
    save_replays: bool = False
    replay_dir: str = "replays"
    accept_open_team_sheet: bool = True

    # --- Teams ---
    team_file: Optional[str] = None
    team_files: List[str] = field(default_factory=list)

    # --- Timer / rate limiting ---
    force_timer_on: bool = True
    rate_limit_battle_cap: int = 12
    rate_limit_cooldown_seconds: float = 180.0
    team_validation_cooldown_seconds: float = 180.0

    # --- Learning ---
    weights_file: str = "data/weights.json"
    reset_weights: bool = False
    learning_rate: float = 0.05
    l2_lambda: float = 0.01
    confidence_k: float = 5.0
    epsilon_start: float = 0.15
    epsilon_decay: float = 0.97
    epsilon_min: float = 0.02
    credit_decay: float = 0.97
    seed: Optional[int] = None

    # --- Tera ---
    tera_min_turn: int = 1
    tera_score_threshold: float = 3.0

    # --- Ops / logging ---
    log_dir: str = "logs"
    results_dir: str = "results"
    log_level: str = "INFO"
    # poke-env's own PSClient logger echoes every raw websocket frame at
    # INFO; that's a firehose we already have a quieter substitute for (the
    # per-battle BattleLogBuffer), so it defaults quieter than our own logs.
    poke_env_log_level: str = "WARNING"
    heartbeat_interval_seconds: float = 30.0
    turn_watchdog_seconds: float = 45.0
    battle_watchdog_seconds: float = 900.0
    connect_max_retries: int = 6
    connect_backoff_base: float = 2.0
    connect_backoff_cap: float = 60.0

    # --- Safety ---
    dry_run: bool = False
    sandbox_max_battles: int = 1000
    sandbox_allow_real_server: bool = True
    on_load_hook: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CONFIG_FIELD_NAMES = {f.name for f in fields(BotConfig)}


def _load_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError(
                f"Cannot read {path}: PyYAML is not installed. "
                "Run `pip install pyyaml` or use a .json config instead."
            )
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text) if text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a top-level mapping.")
    return data


def load_config(
    config_path: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> BotConfig:
    """Builds a BotConfig from defaults <- config file <- CLI overrides."""
    merged: Dict[str, Any] = {}

    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        file_data = _load_file(path)
        unknown = set(file_data) - CONFIG_FIELD_NAMES
        if unknown:
            raise ValueError(f"Unknown config key(s) in {config_path}: {sorted(unknown)}")
        merged.update(file_data)

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None:
                merged[key] = value

    config = BotConfig(**merged)
    _validate(config)
    return config


def _validate(config: BotConfig) -> None:
    errors: List[str] = []

    if config.n_battles < 0:
        errors.append("n_battles must be >= 0")
    if config.max_concurrent_battles < 1:
        errors.append("max_concurrent_battles must be >= 1")
    if config.max_concurrent_battles > config.rate_limit_battle_cap:
        errors.append(
            f"max_concurrent_battles ({config.max_concurrent_battles}) exceeds the "
            f"known Showdown rate-limit cap ({config.rate_limit_battle_cap})"
        )
    if config.mode not in ("ladder", "challenge", "accept"):
        errors.append("mode must be one of: ladder, challenge, accept")
    if config.mode == "challenge" and not config.challenge_target:
        errors.append("mode=challenge requires challenge_target")
    if not (0.0 <= config.epsilon_start <= 1.0):
        errors.append("epsilon_start must be within [0, 1]")
    if not (0.0 <= config.epsilon_min <= config.epsilon_start):
        errors.append("epsilon_min must be within [0, epsilon_start]")
    if config.learning_rate <= 0:
        errors.append("learning_rate must be > 0")
    if config.l2_lambda < 0:
        errors.append("l2_lambda must be >= 0")
    if config.n_battles > config.sandbox_max_battles:
        errors.append(
            f"n_battles ({config.n_battles}) exceeds sandbox_max_battles "
            f"({config.sandbox_max_battles}); raise sandbox_max_battles to override"
        )
    if config.server not in ("showdown", "localhost") and "://" not in config.server:
        errors.append("server must be 'showdown', 'localhost', or a ws(s):// URL")
    if config.server == "showdown" and not config.sandbox_allow_real_server:
        errors.append(
            "server='showdown' but sandbox_allow_real_server=False; "
            "set sandbox_allow_real_server=true to knowingly connect to the real ladder"
        )

    if errors:
        raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))


def apply_env_overrides(overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Lets PS_USERNAME / PS_PASSWORD env vars fill in credentials without
    ever needing to put a password in a config file or on the CLI."""
    overrides = dict(overrides)
    if overrides.get("username") is None and os.environ.get("PS_USERNAME"):
        overrides["username"] = os.environ["PS_USERNAME"]
    if overrides.get("password") is None and os.environ.get("PS_PASSWORD"):
        overrides["password"] = os.environ["PS_PASSWORD"]
    return overrides
