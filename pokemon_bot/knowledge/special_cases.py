"""Ability/item special cases the naive type-chart + base-power evaluation
would otherwise miss: type immunities beyond the type chart, status
immunities, full-HP damage mitigation, and status-move targeting sanity.

Coverage here is intentionally the common/impactful cases, not exhaustive
gen-by-gen trivia. Everything is a plain data table so it's easy to extend.
"""

from __future__ import annotations

from typing import Optional, Set

# ability_id -> PokemonType name it grants full immunity to (and typically a
# secondary effect like healing/boosting, which we don't separately model).
TYPE_IMMUNITY_ABILITIES = {
    "levitate": "GROUND",
    "flashfire": "FIRE",
    "waterabsorb": "WATER",
    "voltabsorb": "ELECTRIC",
    "dryskin": "WATER",
    "sapsipper": "GRASS",
    "lightningrod": "ELECTRIC",
    "stormdrain": "WATER",
    "motordrive": "ELECTRIC",
    "eartheater": "GROUND",
    "wellbakedbody": "FIRE",
}

# ability_id -> set of Status member *names*, or the literal "ALL", that the
# ability makes the holder immune to.
STATUS_IMMUNITY_ABILITIES = {
    "limber": {"PAR"},
    "insomnia": {"SLP"},
    "vitalspirit": {"SLP"},
    "waterveil": {"BRN"},
    "waterbubble": {"BRN"},
    "magmaarmor": {"FRZ"},
    "immunity": {"PSN", "TOX"},
    "pastelveil": {"PSN", "TOX"},
    "comatose": "ALL",
    "leafguard": "ALL",  # only while Sun is active; checked separately
    "shieldsdown": "ALL",  # only while in Meteor Form; checked separately
    "purifyingsalt": "ALL",
    "goodasgold": "ALL_STATUS_MOVES",  # blocks status *moves* entirely, not just conditions
}

# ability_id -> abilities that WANT their holder statused (don't burn/poison
# these opponents if you can avoid it - it helps them).
STATUS_SEEKING_ABILITIES = {"guts", "marvelscale", "quickfeet", "flareboost", "toxicboost", "magicguard"}

# Abilities that halve incoming damage while the holder is at full HP.
FULL_HP_DAMAGE_HALVING_ABILITIES = {"multiscale", "shadowshield"}

# Items that let the holder survive a single hit at 1 HP from full HP
# (Sturdy is the ability equivalent, handled alongside).
SURVIVE_AT_FULL_HP_ITEMS = {"focussash"}
SURVIVE_AT_FULL_HP_ABILITIES = {"sturdy"}

# Powder-category moves fail entirely against Grass-types and Overcoat.
POWDER_MOVE_IDS = {"sporemove", "spore", "stunspore", "sleeppowder", "powder", "cottonspore", "poisonpowder", "rage powder"}
POWDER_IMMUNE_ABILITIES = {"overcoat"}


def is_powder_move(move) -> bool:
    move_id = getattr(move, "id", "") or ""
    return move_id in {"spore", "stunspore", "sleeppowder", "powder", "cottonspore", "poisonpowder"}


def ability_grants_type_immunity(ability: Optional[str], move_type_name: str) -> bool:
    if not ability:
        return False
    return TYPE_IMMUNITY_ABILITIES.get(ability) == move_type_name


def ability_grants_status_immunity(ability: Optional[str], species_forme: str, status_name: str, weather_name: Optional[str]) -> bool:
    if not ability:
        return False
    grant = STATUS_IMMUNITY_ABILITIES.get(ability)
    if grant is None:
        return False
    if grant == "ALL_STATUS_MOVES":
        return False  # handled separately for status *moves*, not conditions
    if grant == "ALL":
        if ability == "leafguard":
            return bool(weather_name and "SUN" in weather_name.upper())
        if ability == "shieldsdown":
            return "meteor" in species_forme.lower()
        return True
    return status_name in grant


def ability_blocks_status_moves(ability: Optional[str]) -> bool:
    return ability == "goodasgold"


def target_wants_status(ability: Optional[str]) -> bool:
    return bool(ability) and ability in STATUS_SEEKING_ABILITIES


def halves_damage_at_full_hp(ability: Optional[str], current_hp_fraction: float) -> bool:
    return bool(ability) and ability in FULL_HP_DAMAGE_HALVING_ABILITIES and current_hp_fraction >= 0.999


def survives_lethal_from_full_hp(ability: Optional[str], item: Optional[str], current_hp_fraction: float, is_multi_hit: bool) -> bool:
    if is_multi_hit or current_hp_fraction < 0.999:
        return False
    return (ability in SURVIVE_AT_FULL_HP_ABILITIES) or (item in SURVIVE_AT_FULL_HP_ITEMS)


def is_choice_item(item: Optional[str]) -> bool:
    return item in {"choiceband", "choicespecs", "choicescarf"}


def terrain_blocks_status(terrain_name: Optional[str], status_name: str, grounded: bool) -> bool:
    if not terrain_name or not grounded:
        return False
    if "MISTY" in terrain_name.upper():
        return True  # blocks all major status conditions for grounded Pokemon
    if "ELECTRIC" in terrain_name.upper() and status_name == "SLP":
        return True
    return False
