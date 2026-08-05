"""Known-sets priors, archetype guessing, and set/stat inference.

poke-env never learns an opponent's exact EV spread/nature (Showdown simply
doesn't send that information), and it never populates `Pokemon.stats` for
anything but our own team (whose exact stats arrive in the `request`
message). Without stats, poke_env.calc.damage_calc_gen9.calculate_damage
can't run at all for the opponent's side.

So we *estimate* opponent stats every turn from a small, editable prior
table (role tags -> EV/nature archetype) plus a generic base-stat fallback,
and refine the guess as more of its moveset/items are revealed. This is a
heuristic, not real information - it's meant to be roughly right, not exact.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

from poke_env.data import GenData
from poke_env.stats import compute_raw_stats

# species_id -> role tags. Deliberately a curated seed list of common,
# high-impact threats rather than an exhaustive dex. Extend freely.
ROLE_HINTS: Dict[str, Set[str]] = {
    "greattusk": {"pivot", "physical_attacker", "wincon"},
    "kingambit": {"setup_sweeper", "wincon", "physical_attacker"},
    "dragapult": {"setup_sweeper", "speed_control", "physical_attacker"},
    "gholdengo": {"special_wall", "wincon", "special_attacker"},
    "ironmoth": {"special_attacker", "setup_sweeper"},
    "ironvaliant": {"setup_sweeper", "physical_attacker", "special_attacker"},
    "landorustherian": {"pivot", "hazard_setter", "physical_wall"},
    "glimmora": {"hazard_setter", "special_attacker"},
    "toxapex": {"wall", "special_wall", "cleric"},
    "corviknight": {"pivot", "physical_wall", "hazard_removal"},
    "skarmory": {"physical_wall", "hazard_setter", "hazard_removal"},
    "clefable": {"wall", "special_wall", "cleric"},
    "dondozo": {"wall", "physical_wall", "wincon"},
    "garganacl": {"wall", "physical_wall", "wincon"},
    "amoonguss": {"wall", "special_wall", "pivot"},
    "rotomwash": {"pivot", "special_wall"},
    "greninja": {"speed_control", "special_attacker", "setup_sweeper"},
    "weavile": {"speed_control", "physical_attacker", "setup_sweeper"},
    "baxcalibur": {"setup_sweeper", "wincon", "physical_attacker"},
    "chienpao": {"setup_sweeper", "physical_attacker", "wincon"},
    "chiyu": {"special_attacker", "wincon"},
    "ironbundle": {"speed_control", "special_attacker", "setup_sweeper"},
    "ironhands": {"physical_attacker", "wincon"},
    "greatbeetle": set(),
    "tornadustherian": {"speed_control", "pivot", "special_attacker"},
    "torkoal": {"weather_setter"},
    "pelipper": {"weather_setter"},
    "politoed": {"weather_setter"},
    "ninetales": {"weather_setter"},
    "ninetalesalola": {"weather_setter"},
    "hatterene": {"trick_room_setter", "special_attacker"},
    "indeedee": {"trick_room_setter"},
    "indeedeef": {"trick_room_setter"},
    "torterra": {"trick_room_abuser", "hazard_setter"},
    "hariyama": {"trick_room_abuser", "physical_attacker"},
    "ditto": {"choice_user"},
    "greninjaash": {"setup_sweeper", "special_attacker"},
    "tinglu": {"hazard_setter", "physical_wall", "wincon"},
    "tinkaton": {"physical_attacker", "setup_sweeper"},
    "samurotthisui": {"hazard_setter", "physical_attacker"},
    "cinderace": {"choice_user", "physical_attacker", "hazard_setter"},
    "kyuremterian": {"wincon", "special_attacker"},
    "urshifu": {"physical_attacker", "wincon"},
    "urshifurapidstrike": {"physical_attacker", "wincon"},
}

OFFENSIVE_NATURE_PHYSICAL = "adamant"
OFFENSIVE_NATURE_PHYSICAL_FAST = "jolly"
OFFENSIVE_NATURE_SPECIAL = "modest"
OFFENSIVE_NATURE_SPECIAL_FAST = "timid"
WALL_NATURE_PHYSICAL = "bold"
WALL_NATURE_SPECIAL = "calm"
NEUTRAL_NATURE = "serious"

STAT_ORDER = ["hp", "atk", "def", "spa", "spd", "spe"]


def get_role_tags(species: str) -> Set[str]:
    return ROLE_HINTS.get(species, set())


def guess_archetype(species_list: Iterable[str]) -> Tuple[str, Dict[str, float]]:
    """Scores each archetype from whatever species are known so far (works
    at teampreview with species only, and improves nothing further without
    revealed moves - this is a *team composition* guess, not a per-mon set
    guess; see infer_set_and_stats for the latter).
    """
    scores = {"hyper_offense": 0.0, "balance": 1.0, "stall": 0.0, "weather": 0.0, "trick_room": 0.0}
    for species in species_list:
        tags = get_role_tags(species)
        if {"setup_sweeper", "wincon", "speed_control"} & tags:
            scores["hyper_offense"] += 2.0
        if "hazard_setter" in tags:
            scores["hyper_offense"] += 1.0
        if {"wall", "special_wall", "physical_wall", "hazard_removal", "cleric"} & tags:
            scores["stall"] += 2.0
        if "weather_setter" in tags:
            scores["weather"] += 3.0
        if "weather_abuser" in tags:
            scores["weather"] += 1.0
        if "trick_room_setter" in tags:
            scores["trick_room"] += 3.0
        if "trick_room_abuser" in tags:
            scores["trick_room"] += 1.0
        if "pivot" in tags:
            scores["balance"] += 1.0
    dominant = max(scores, key=lambda k: scores[k])
    return dominant, scores


def _infer_offensive_orientation(pokemon) -> str:
    revealed_categories = [m.category.name for m in pokemon.moves.values() if m.category.name != "STATUS"]
    if revealed_categories:
        physical = revealed_categories.count("PHYSICAL")
        special = revealed_categories.count("SPECIAL")
        if physical > special:
            return "physical"
        if special > physical:
            return "special"
    base = pokemon.base_stats
    if base["atk"] > base["spa"] * 1.1:
        return "physical"
    if base["spa"] > base["atk"] * 1.1:
        return "special"
    return "mixed"


def infer_spread(pokemon) -> Tuple[List[int], List[int], str]:
    """Returns (evs, ivs, nature) - a best-effort guess, not ground truth."""
    tags = get_role_tags(pokemon.species)
    ivs = [31] * 6
    orientation = _infer_offensive_orientation(pokemon)

    if {"wall", "physical_wall", "special_wall"} & tags:
        if "physical_wall" in tags or ("special_wall" not in tags and pokemon.base_stats["def"] >= pokemon.base_stats["spd"]):
            evs = [252, 0, 252, 0, 4, 0]
            nature = WALL_NATURE_PHYSICAL
        else:
            evs = [252, 0, 4, 0, 252, 0]
            nature = WALL_NATURE_SPECIAL
        return evs, ivs, nature

    if {"setup_sweeper", "wincon", "speed_control", "physical_attacker", "special_attacker"} & tags or orientation != "mixed":
        if orientation == "special":
            fast = pokemon.base_stats["spe"] >= 90
            evs = [0, 0, 4, 252, 0, 252]
            nature = OFFENSIVE_NATURE_SPECIAL_FAST if fast else OFFENSIVE_NATURE_SPECIAL
        else:
            fast = pokemon.base_stats["spe"] >= 90
            evs = [0, 252, 0, 0, 4, 252]
            nature = OFFENSIVE_NATURE_PHYSICAL_FAST if fast else OFFENSIVE_NATURE_PHYSICAL
        return evs, ivs, nature

    # Unknown role: assume a balanced, random-battle-like neutral spread.
    return [85, 85, 85, 85, 85, 85], ivs, NEUTRAL_NATURE


def already_has_exact_stats(pokemon) -> bool:
    stats = pokemon.stats
    return bool(stats) and all(v is not None for v in stats.values())


def apply_estimated_stats(pokemon, gen: int) -> bool:
    """Populates pokemon.stats with an estimate if (and only if) exact
    stats aren't already known (i.e. it's not one of our own Pokemon, whose
    real stats poke-env already filled in from the server's `request`).
    Returns True if an estimate was applied.
    """
    if already_has_exact_stats(pokemon):
        return False
    evs, ivs, nature = infer_spread(pokemon)
    try:
        raw = compute_raw_stats(pokemon.species, evs, ivs, pokemon.level, nature, GenData.from_gen(gen))
    except KeyError:
        return False
    pokemon.stats = {stat: val for stat, val in zip(STAT_ORDER, raw)}
    return True
