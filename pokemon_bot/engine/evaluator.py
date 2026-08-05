"""Core position/action evaluation: real gen9 damage calculation (via
poke_env.calc), KO-probability proxy, HP-to-value curve, damage bands,
priority brackets, hazard chip prediction, and weather/terrain counters.

This module computes *inputs* (numbers, probabilities, booleans) about a
candidate action. pokemon_bot.engine.decisions turns those inputs into a
weighted score and a trained-feature breakdown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from poke_env.battle.effect import Effect
from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.side_condition import STACKABLE_CONDITIONS, SideCondition
from poke_env.battle.status import Status
from poke_env.calc.damage_calc_gen9 import calculate_damage

from pokemon_bot.infra.watchdog import TurnStats
from pokemon_bot.knowledge import special_cases
from pokemon_bot.knowledge.sets import apply_estimated_stats

logger = logging.getLogger("pokemon_bot.evaluator")

WEATHER_DURATION = 5
TERRAIN_DURATION = 5
FIELD_EFFECT_DURATION = 5
SIDE_CONDITION_DURATION = {
    SideCondition.TAILWIND: 4,
    SideCondition.REFLECT: 5,
    SideCondition.LIGHT_SCREEN: 5,
    SideCondition.AURORA_VEIL: 5,
    SideCondition.SAFEGUARD: 5,
    SideCondition.MIST: 5,
}
INDEFINITE_WEATHER = {"DESOLATELAND", "PRIMORDIALSEA", "DELTASTREAM"}

_BOOST_TABLE = {n: (2 + n) / 2 if n >= 0 else 2 / (2 - n) for n in range(-6, 7)}


def side_condition_turns_left(battle, condition: SideCondition, is_ours: bool) -> int:
    """Turns left on a non-stackable side condition (screens, Tailwind,
    Safeguard, Mist) - stackable ones (Spikes, Toxic Spikes) have no
    duration and aren't meaningful here."""
    conditions = battle.side_conditions if is_ours else battle.opponent_side_conditions
    start_turn = conditions.get(condition)
    if start_turn is None or condition in STACKABLE_CONDITIONS:
        return 0
    duration = SIDE_CONDITION_DURATION.get(condition, FIELD_EFFECT_DURATION)
    return max(0, duration - (battle.turn - start_turn))


def boost_multiplier(stage: int) -> float:
    return _BOOST_TABLE.get(max(-6, min(6, stage)), 1.0)


def hp_value(hp_fraction: float) -> float:
    """Concave HP-to-value curve: marginal value of HP is higher near zero
    than near full, so the engine cares disproportionately about not letting
    a Pokemon get chipped into KO range, and about healing when low - rather
    than treating "100% -> 90%" the same as "20% -> 10%".
    """
    hp_fraction = max(0.0, min(1.0, hp_fraction))
    return hp_fraction ** 0.6


def damage_band(frac_of_max_hp: float) -> str:
    if frac_of_max_hp < 0.10:
        return "negligible"
    if frac_of_max_hp < 0.25:
        return "chip"
    if frac_of_max_hp < 0.50:
        return "heavy"
    if frac_of_max_hp < 0.80:
        return "severe"
    return "lethal_range"


def ko_probability(min_dmg: float, max_dmg: float, current_hp: float, n_hits: int = 1) -> float:
    """Exact discrete proxy over Showdown's 16 damage rolls (85%-100% of
    the max roll, in 1% steps), rather than a continuous approximation.
    Multi-hit moves are approximated by scaling the roll distribution by
    expected hit count - not exact (each hit's roll is independent), but a
    reasonable proxy without simulating every hit-count/roll combination.
    """
    if max_dmg <= 0 or current_hp <= 0:
        return 0.0 if max_dmg <= 0 else 1.0
    effective_min = min_dmg * n_hits
    effective_max = max_dmg * n_hits
    if effective_min >= current_hp:
        return 1.0
    if effective_max < current_hp:
        return 0.0
    rolls = [effective_min + (effective_max - effective_min) * i / 15 for i in range(16)]
    hits = sum(1 for r in rolls if r >= current_hp)
    return hits / 16.0


@dataclass
class DamageCache:
    _store: Dict[tuple, Optional[Tuple[float, float]]] = field(default_factory=dict)

    def get_or_compute(self, key: tuple, compute, turn_stats: Optional[TurnStats] = None):
        if key in self._store:
            if turn_stats:
                turn_stats.record_cache(hit=True)
            return self._store[key]
        if turn_stats:
            turn_stats.record_cache(hit=False)
        value = compute()
        self._store[key] = value
        return value


def get_identifier(battle, pokemon: Pokemon) -> Optional[str]:
    for ident, p in battle.team.items():
        if p is pokemon:
            return ident
    for ident, p in battle.opponent_team.items():
        if p is pokemon:
            return ident
    return None


def ensure_stats(battle, pokemon: Pokemon) -> None:
    if pokemon is not None:
        apply_estimated_stats(pokemon, battle.gen)


def compute_damage_range(
    battle,
    attacker: Pokemon,
    defender: Pokemon,
    move: Move,
    cache: DamageCache,
    turn_stats: Optional[TurnStats] = None,
    is_critical: bool = False,
) -> Optional[Tuple[float, float]]:
    ensure_stats(battle, attacker)
    ensure_stats(battle, defender)
    atk_id = get_identifier(battle, attacker)
    def_id = get_identifier(battle, defender)
    if atk_id is None or def_id is None:
        return None

    key = (atk_id, def_id, move.id, is_critical, battle.turn)

    def _compute():
        try:
            return calculate_damage(atk_id, def_id, move, battle, is_critical=is_critical)
        except Exception as exc:  # noqa: BLE001 - calc has many implicit assumptions
            logger.debug("damage calc failed for %s -> %s with %s: %s", atk_id, def_id, move.id, exc)
            return None

    return cache.get_or_compute(key, _compute, turn_stats)


def move_type_immune_via_ability(move: Move, defender: Pokemon) -> bool:
    if getattr(move, "type", None) is None:
        return False
    return special_cases.ability_grants_type_immunity(defender.ability, move.type.name)


def status_blocked(battle, move: Move, attacker: Pokemon, defender: Pokemon) -> Tuple[bool, str]:
    """Checks whether inflicting `move`'s status effect on `defender` would
    simply fail. Returns (blocked, reason)."""
    if move.status is None:
        return False, ""
    status_name = move.status.name

    if defender.status is not None:
        return True, "already statused"

    if special_cases.is_powder_move(move):
        if defender.type_1.name == "GRASS" or (defender.type_2 and defender.type_2.name == "GRASS"):
            return True, "grass-type immune to powder"
        if defender.ability in special_cases.POWDER_IMMUNE_ABILITIES:
            return True, "overcoat blocks powder moves"

    if special_cases.ability_grants_status_immunity(
        defender.ability, defender.species, status_name,
        next(iter(battle.weather), None).name if battle.weather else None,
    ):
        return True, f"{defender.ability} grants {status_name} immunity"

    terrain = next((f for f in battle.fields if "TERRAIN" in f.name), None)
    if terrain is not None and special_cases.terrain_blocks_status(
        terrain.name, status_name, battle.is_grounded(defender)
    ):
        return True, f"{terrain.name} blocks {status_name}"

    if status_name in ("PSN", "TOX"):
        types = {defender.type_1.name, defender.type_2.name if defender.type_2 else None}
        if "POISON" in types or "STEEL" in types:
            return True, "poison/steel immune to poison"
    if status_name == "PAR" and defender.type_1.name == "ELECTRIC" or (
        status_name == "PAR" and defender.type_2 and defender.type_2.name == "ELECTRIC"
    ):
        return True, "electric-type immune to paralysis"
    if status_name == "FRZ" and (
        defender.type_1.name == "ICE" or (defender.type_2 and defender.type_2.name == "ICE")
    ):
        return True, "ice-type immune to freeze"

    return False, ""


def status_move_blocked(defender: Pokemon) -> bool:
    return special_cases.ability_blocks_status_moves(defender.ability)


def target_ability_wants_status(defender: Pokemon) -> bool:
    return special_cases.target_wants_status(defender.ability)


def survives_as_lethal_hit(attacker: Pokemon, defender: Pokemon, move: Move, is_lethal_roll: bool) -> bool:
    """True if defender would NOT actually faint despite the raw damage
    number reaching/exceeding its HP (Sturdy / Focus Sash / disguise-style
    mechanics)."""
    if not is_lethal_roll:
        return False
    if special_cases.survives_lethal_from_full_hp(
        defender.ability, defender.item, defender.current_hp_fraction, is_multi_hit=move.n_hit != (1, 1)
    ):
        return True
    if Effect.DISGUISE in defender.effects:
        return True
    return False


def full_hp_damage_halved(defender: Pokemon) -> bool:
    return special_cases.halves_damage_at_full_hp(defender.ability, defender.current_hp_fraction)


def effective_priority(move: Move, attacker: Pokemon) -> int:
    priority = move.priority
    ability = attacker.ability
    if ability == "prankster" and move.category == MoveCategory.STATUS:
        priority += 1
    if ability == "galewings" and move.type is not None and move.type.name == "FLYING" and attacker.current_hp_fraction >= 0.999:
        priority += 1
    if ability == "triage" and move.heal:
        priority += 3
    return priority


def effective_speed(battle, pokemon: Pokemon, is_ours: bool) -> float:
    stats = pokemon.stats
    base_speed = stats.get("spe") if stats else None
    if base_speed is None:
        apply_estimated_stats(pokemon, battle.gen)
        base_speed = pokemon.stats.get("spe", pokemon.base_stats["spe"])
    speed = base_speed * boost_multiplier(pokemon.boosts.get("spe", 0))
    if pokemon.status == Status.PAR and pokemon.ability != "quickfeet":
        speed *= 0.5
    side_conditions = battle.side_conditions if is_ours else battle.opponent_side_conditions
    if SideCondition.TAILWIND in side_conditions:
        speed *= 2.0
    if pokemon.item == "choicescarf":
        speed *= 1.5
    if pokemon.ability == "unburden" and pokemon.item is None:
        speed *= 2.0
    return speed


def we_move_first(battle, my_move: Move, opp_move_priority_guess: int = 0) -> bool:
    """Best-effort turn-order guess: compares effective priority brackets
    first, then effective speed (respecting Trick Room's reversal).
    """
    my_pokemon = battle.active_pokemon
    opp_pokemon = battle.opponent_active_pokemon
    my_priority = effective_priority(my_move, my_pokemon)
    if my_priority != opp_move_priority_guess:
        return my_priority > opp_move_priority_guess

    my_speed = effective_speed(battle, my_pokemon, is_ours=True)
    opp_speed = effective_speed(battle, opp_pokemon, is_ours=False)
    trick_room = Field.TRICK_ROOM in battle.fields
    if trick_room:
        return my_speed < opp_speed
    return my_speed > opp_speed


@dataclass
class HazardPrediction:
    expected_hp_frac_loss: float
    inflicts_status: Optional[str]
    speed_drop_stages: int


def predict_hazard_chip(battle, side_conditions: Dict[SideCondition, int], incoming: Pokemon) -> HazardPrediction:
    if incoming.item == "heavydutyboots" or incoming.ability == "magicguard":
        return HazardPrediction(0.0, None, 0)

    grounded = battle.is_grounded(incoming)
    loss = 0.0
    status: Optional[str] = None
    speed_drop = 0

    if SideCondition.STEALTH_ROCK in side_conditions:
        from poke_env.battle.pokemon_type import PokemonType

        mult = incoming.damage_multiplier(PokemonType.ROCK)
        loss += 0.125 * mult

    if grounded:
        spikes_layers = side_conditions.get(SideCondition.SPIKES, 0)
        if spikes_layers:
            loss += {1: 1 / 8, 2: 1 / 6, 3: 1 / 4}.get(min(spikes_layers, 3), 0.0)

        toxic_layers = side_conditions.get(SideCondition.TOXIC_SPIKES, 0)
        if toxic_layers:
            types = {incoming.type_1.name, incoming.type_2.name if incoming.type_2 else None}
            if "POISON" in types:
                status = None  # poison-types absorb toxic spikes (removes them), no status
            elif "STEEL" in types:
                pass
            else:
                status = "TOX" if toxic_layers >= 2 else "PSN"

        if SideCondition.STICKY_WEB in side_conditions:
            speed_drop = -1

    return HazardPrediction(min(loss, 1.0), status, speed_drop)


@dataclass
class FieldTurnsLeft:
    weather_name: Optional[str]
    weather_turns_left: int
    terrain_name: Optional[str]
    terrain_turns_left: int
    trick_room_turns_left: int
    gravity_turns_left: int


def field_turns_left(battle) -> FieldTurnsLeft:
    weather_name, weather_turns = None, 0
    for w, start_turn in battle.weather.items():
        weather_name = w.name
        weather_turns = 9999 if w.name in INDEFINITE_WEATHER else max(0, WEATHER_DURATION - (battle.turn - start_turn))

    terrain_name, terrain_turns = None, 0
    trick_room_turns = 0
    gravity_turns = 0
    for f, start_turn in battle.fields.items():
        elapsed = battle.turn - start_turn
        if "TERRAIN" in f.name:
            terrain_name = f.name
            terrain_turns = max(0, TERRAIN_DURATION - elapsed)
        elif f == Field.TRICK_ROOM:
            trick_room_turns = max(0, FIELD_EFFECT_DURATION - elapsed)
        elif f == Field.GRAVITY:
            gravity_turns = max(0, FIELD_EFFECT_DURATION - elapsed)

    return FieldTurnsLeft(weather_name, weather_turns, terrain_name, terrain_turns, trick_room_turns, gravity_turns)
