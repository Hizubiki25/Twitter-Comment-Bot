"""Command-line entry point. CLI flags override the config file, which
overrides the built-in defaults (see config.load_config)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import fields
from typing import Any, Dict

from pokemon_bot.config import BotConfig, apply_env_overrides, load_config
from pokemon_bot.runner import HealthCheckError, run
from pokemon_bot.teams import TeamValidationError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pokemon-bot",
        description="Self-learning Pokemon Showdown battle bot (poke-env based).",
    )
    p.add_argument("--config", help="Path to a JSON or YAML config file.")

    account = p.add_argument_group("account")
    account.add_argument("--username", help="Showdown username (omit for an auto-generated guest name).")
    account.add_argument("--password", help="Showdown password. Prefer the PS_PASSWORD env var.")
    account.add_argument("--avatar", help="Avatar name to set on login.")

    conn = p.add_argument_group("connection")
    conn.add_argument("--server", help="'showdown', 'localhost', or a ws(s):// URL.")
    conn.add_argument("--websocket-url", dest="websocket_url")
    conn.add_argument("--authentication-url", dest="authentication_url")

    battle = p.add_argument_group("battle session")
    battle.add_argument("--format", dest="battle_format", help="e.g. gen9ou, gen9randombattle.")
    battle.add_argument("--battles", dest="n_battles", type=int, help="Number of battles to play.")
    battle.add_argument("--mode", choices=["ladder", "challenge", "accept"])
    battle.add_argument("--challenge", dest="challenge_target", help="Username to challenge/accept from.")
    battle.add_argument("--max-concurrent", dest="max_concurrent_battles", type=int)
    battle.add_argument("--save-replays", dest="save_replays", action="store_true", default=None)
    battle.add_argument("--no-save-replays", dest="save_replays", action="store_false", default=None)
    battle.add_argument("--replay-dir", dest="replay_dir")
    battle.add_argument("--reject-open-team-sheet", dest="accept_open_team_sheet", action="store_false", default=None)

    teams = p.add_argument_group("teams")
    teams.add_argument("--team", dest="team_file", help="Path to a Showdown export or packed team file.")
    teams.add_argument("--teams", dest="team_files", nargs="+", help="Multiple team files to rotate between.")

    timer = p.add_argument_group("timer / rate limiting")
    timer.add_argument("--no-timer", dest="force_timer_on", action="store_false", default=None)
    timer.add_argument("--rate-limit-cap", dest="rate_limit_battle_cap", type=int)
    timer.add_argument("--rate-limit-cooldown", dest="rate_limit_cooldown_seconds", type=float)

    learn = p.add_argument_group("learning")
    learn.add_argument("--weights-file", dest="weights_file")
    learn.add_argument("--reset-weights", dest="reset_weights", action="store_true", default=None)
    learn.add_argument("--learning-rate", dest="learning_rate", type=float)
    learn.add_argument("--l2-lambda", dest="l2_lambda", type=float)
    learn.add_argument("--confidence-k", dest="confidence_k", type=float)
    learn.add_argument("--epsilon", dest="epsilon_start", type=float)
    learn.add_argument("--epsilon-decay", dest="epsilon_decay", type=float)
    learn.add_argument("--epsilon-min", dest="epsilon_min", type=float)
    learn.add_argument("--credit-decay", dest="credit_decay", type=float)
    learn.add_argument("--seed", dest="seed", type=int)

    tera = p.add_argument_group("tera")
    tera.add_argument("--tera-min-turn", dest="tera_min_turn", type=int)
    tera.add_argument("--tera-threshold", dest="tera_score_threshold", type=float)

    ops = p.add_argument_group("ops")
    ops.add_argument("--log-dir", dest="log_dir")
    ops.add_argument("--results-dir", dest="results_dir")
    ops.add_argument("--log-level", dest="log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ops.add_argument(
        "--poke-env-log-level", dest="poke_env_log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity of poke-env's own raw websocket-frame logging (default WARNING).",
    )
    ops.add_argument("--on-load-hook", dest="on_load_hook", help="dotted.path:callable run once at startup.")

    safety = p.add_argument_group("safety")
    safety.add_argument("--dry-run", dest="dry_run", action="store_true", default=None)
    safety.add_argument("--sandbox-max-battles", dest="sandbox_max_battles", type=int)
    safety.add_argument("--no-real-server", dest="sandbox_allow_real_server", action="store_false", default=None)

    return p


def args_to_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    field_names = {f.name for f in fields(BotConfig)}
    return {k: v for k, v in vars(args).items() if k in field_names and v is not None}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = apply_env_overrides(args_to_overrides(args))

    try:
        config = load_config(args.config, overrides)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        return asyncio.run(run(config))
    except HealthCheckError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except TeamValidationError as exc:
        print(f"Team error: {exc}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
