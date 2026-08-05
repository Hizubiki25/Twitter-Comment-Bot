"""Team import in Showdown format (packed or human-readable export), with
validation and rotation across multiple team files.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

from poke_env.teambuilder.constant_teambuilder import ConstantTeambuilder
from poke_env.teambuilder.teambuilder import Teambuilder


class TeamValidationError(ValueError):
    pass


def load_team_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise TeamValidationError(f"Team file not found: {path}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise TeamValidationError(f"Team file is empty: {path}")
    return text


def validate_team_text(text: str, source: str = "<team>") -> ConstantTeambuilder:
    """Parses Showdown export or packed-format team text, raising a clear
    error if it doesn't parse. poke-env's ConstantTeambuilder auto-detects
    packed vs. human-readable export format (packed teams contain '|').
    """
    try:
        builder = ConstantTeambuilder(text)
        if not builder.team:
            raise TeamValidationError(f"{source} parsed to zero Pokemon.")
        return builder
    except TeamValidationError:
        raise
    except Exception as exc:  # poke-env raises bare exceptions on malformed teams
        raise TeamValidationError(f"Could not parse team from {source}: {exc}") from exc


class RotatingTeambuilder(Teambuilder):
    """Cycles through one or more validated teams, one per battle."""

    def __init__(self, packed_teams: List[str], shuffle: bool = True):
        if not packed_teams:
            raise TeamValidationError("RotatingTeambuilder requires at least one team.")
        self._teams = list(packed_teams)
        self._shuffle = shuffle
        self._index = 0

    def yield_team(self) -> str:
        if self._shuffle:
            return random.choice(self._teams)
        team = self._teams[self._index % len(self._teams)]
        self._index += 1
        return team


def build_teambuilder(
    team_file: Optional[str], team_files: Optional[List[str]]
) -> Optional[Teambuilder]:
    """Returns a Teambuilder for the configured team file(s), or None for
    formats that don't need one (e.g. Random Battle).
    """
    paths = list(team_files or [])
    if team_file:
        paths.insert(0, team_file)
    if not paths:
        return None

    packed_teams = []
    for path in paths:
        text = load_team_text(path)
        builder = validate_team_text(text, source=path)
        packed_teams.append(builder.packed_team)

    if len(packed_teams) == 1:
        return ConstantTeambuilder(packed_teams[0])
    return RotatingTeambuilder(packed_teams)
