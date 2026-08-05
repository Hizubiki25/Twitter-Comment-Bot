"""Clause-aware behavior: interpret battle.rules (raw `|rule|` protocol
strings) into flags the decision engine can check before, e.g., trying to
sleep a second opposing Pokemon under Sleep Clause.
"""

from __future__ import annotations

from typing import List, Set

_CLAUSE_KEYWORDS = {
    "sleep_clause": ["sleep clause"],
    "freeze_clause": ["freeze clause"],
    "species_clause": ["species clause"],
    "ohko_clause": ["ohko clause"],
    "evasion_clause": ["evasion"],
    "endless_battle_clause": ["endless battle"],
    "moody_clause": ["moody clause"],
    "baton_pass_clause": ["baton pass clause"],
    "same_type_clause": ["same type clause"],
    "item_clause": ["item clause"],
}


def parse_clauses(rules: List[str]) -> Set[str]:
    flags: Set[str] = set()
    lowered = [r.lower() for r in rules]
    for flag, keywords in _CLAUSE_KEYWORDS.items():
        if any(any(kw in rule for kw in keywords) for rule in lowered):
            flags.add(flag)
    return flags


def sleep_clause_active(clauses: Set[str]) -> bool:
    return "sleep_clause" in clauses


def opponent_has_sleeping_pokemon(opponent_team) -> bool:
    from poke_env.battle.status import Status

    return any(p.status == Status.SLP for p in opponent_team.values())
