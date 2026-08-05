"""The actual choose_move / teampreview decision engine.

Builds every legal candidate action (moves, tera-move variants, switches),
scores each with the trained WeightVector against the real-mechanics inputs
from `evaluator`, and picks one via an epsilon-greedy exploration/
exploitation dial. The winning candidate's feature contributions are logged
into a TrainingLog so the post-battle trainer can credit/blame them.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from poke_env.battle.effect import Effect
from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.target import Target
from poke_env.data import GenData
from poke_env.player.battle_order import DefaultBattleOrder, SingleBattleOrder

from pokemon_bot.engine import evaluator as ev
from pokemon_bot.infra.watchdog import TurnStats
from pokemon_bot.knowledge import special_cases
from pokemon_bot.knowledge.clauses import opponent_has_sleeping_pokemon, sleep_clause_active
from pokemon_bot.knowledge.sets import guess_archetype
from pokemon_bot.learning.trainer import TrainingLog
from pokemon_bot.learning.weights import WeightVector

logger = logging.getLogger("pokemon_bot.decisions")

HAZARD_REMOVAL_MOVE_IDS = {"rapidspin", "defog", "courtchange", "mortalspin", "tidyup"}
HAZARD_SIDE_CONDITIONS = {
    SideCondition.STEALTH_ROCK,
    SideCondition.SPIKES,
    SideCondition.TOXIC_SPIKES,
    SideCondition.STICKY_WEB,
}


@dataclass
class Candidate:
    order: object
    score: float
    desc: str
    contributions: Dict[Tuple[str, str], float] = field(default_factory=dict)
    switch_contributions: List[Tuple[str, str, float]] = field(default_factory=list)

    def add(self, weights: WeightVector, category: str, feature: str, magnitude: float) -> None:
        if magnitude == 0:
            return
        self.contributions[(category, feature)] = self.contributions.get((category, feature), 0.0) + magnitude
        self.score += weights.value(category, feature) * magnitude

    def add_switch(self, weights: WeightVector, opponent_type: str, my_type: str, magnitude: float) -> None:
        self.switch_contributions.append((opponent_type, my_type, magnitude))
        self.score += weights.switch_bonus(opponent_type, my_type) * magnitude


def remaining_count(team: Dict[str, Pokemon]) -> int:
    return sum(1 for p in team.values() if not p.fainted)


def is_endgame(battle) -> bool:
    # Guard against "team not populated yet" (e.g. before either side has
    # sent out a Pokemon) reading as 0 remaining -> falsely "endgame".
    our_alive = remaining_count(battle.team)
    opp_alive = remaining_count(battle.opponent_team)
    return (0 < our_alive <= 2) or (0 < opp_alive <= 2)


def identify_wincon(battle) -> Optional[str]:
    """Rough heuristic: among our alive Pokemon, the one with the best
    aggregate STAB effectiveness against the opponent's remaining alive
    Pokemon, weighted by its own remaining HP.
    """
    best_id, best_score = None, -1.0
    for ident, mon in battle.team.items():
        if mon.fainted:
            continue
        offense = 0.0
        alive_opp = [o for o in battle.opponent_team.values() if not o.fainted]
        for opp in alive_opp or battle.opponent_team.values():
            offense += max(
                opp.damage_multiplier(mon.type_1),
                opp.damage_multiplier(mon.type_2) if mon.type_2 else 0.0,
            )
        offense *= ev.hp_value(mon.current_hp_fraction)
        if offense > best_score:
            best_score, best_id = offense, ident
    return best_id


def is_choice_locked(pokemon: Pokemon) -> Optional[Move]:
    if not special_cases.is_choice_item(pokemon.item):
        return None
    for move in pokemon.moves.values():
        if move.is_last_used:
            return move
    return None


def estimate_incoming_threat(battle, cache: ev.DamageCache, turn_stats: TurnStats) -> Tuple[float, float]:
    """Best-effort estimate of (damage_frac, ko_probability) if the
    opponent hits our active Pokemon with their scariest *known* move this
    turn. Falls back to a coarse ratio estimate when nothing is revealed
    yet (early game / freshly switched-in opponent).
    """
    attacker = battle.opponent_active_pokemon
    defender = battle.active_pokemon
    if attacker is None or defender is None:
        return 0.0, 0.0

    ev.ensure_stats(battle, attacker)
    ev.ensure_stats(battle, defender)
    defender_max_hp = defender.stats.get("hp") or defender.max_hp or 1
    defender_cur_hp = defender.current_hp_fraction * defender_max_hp

    revealed = [m for m in attacker.moves.values() if m.category != MoveCategory.STATUS]
    if not revealed:
        atk_stat = max(attacker.base_stats["atk"], attacker.base_stats["spa"])
        def_stat = (defender.stats.get("def", 0) + defender.stats.get("spd", 0)) / 2 or 1
        frac = min(0.6, 0.22 * (atk_stat / def_stat))
        return frac, min(1.0, frac * 1.3)

    best_frac, best_ko = 0.0, 0.0
    for move in revealed:
        rng = ev.compute_damage_range(battle, attacker, defender, move, cache, turn_stats)
        if not rng:
            continue
        _, max_d = rng
        frac = min(1.0, max_d / defender_max_hp)
        ko = ev.ko_probability(rng[0], rng[1], defender_cur_hp, n_hits=move.expected_hits)
        if frac > best_frac:
            best_frac = frac
        if ko > best_ko:
            best_ko = ko
    return best_frac, best_ko


def score_move(
    battle,
    move: Move,
    weights: WeightVector,
    cache: ev.DamageCache,
    turn_stats: TurnStats,
    clauses: Set[str],
    endgame_mult: float,
    wincon_id: Optional[str],
    tera: bool,
) -> Candidate:
    attacker = battle.active_pokemon
    defender = battle.opponent_active_pokemon
    desc = f"move:{move.id}" + (" +tera" if tera else "")
    cand = Candidate(order=None, score=0.0, desc=desc)

    if attacker is None or defender is None:
        # Defensive: shouldn't normally happen (a move request implies both
        # an active attacker and a known opponent), but never crash the
        # whole turn's decision over a protocol edge case.
        return cand

    ev.ensure_stats(battle, attacker)
    ev.ensure_stats(battle, defender)

    target_has_sub = Effect.SUBSTITUTE in defender.effects
    move_flags = move.entry.get("flags", {})
    sub_bypasses = bool(move_flags.get("sound")) or bool(move_flags.get("bypasssub"))

    # --- Damage / KO potential ---
    if move.category != MoveCategory.STATUS:
        blocked = ev.move_type_immune_via_ability(move, defender) or defender.damage_multiplier(move) == 0
        if not blocked:
            rng = ev.compute_damage_range(battle, attacker, defender, move, cache, turn_stats, is_critical=False)
            if rng:
                min_d, max_d = rng
                defender_max_hp = defender.stats.get("hp") or defender.max_hp or 1
                defender_cur_hp = defender.current_hp_fraction * defender_max_hp

                if target_has_sub and not sub_bypasses:
                    # Substitute absorbs up to ~25% of the user's max HP; we
                    # don't track the sub's own remaining HP, so cap the
                    # credited damage fraction as an approximation.
                    max_d = min(max_d, defender_max_hp * 0.25)
                    min_d = min(min_d, max_d)

                dmg_frac = min(1.0, max_d / defender_max_hp)
                ko_prob = ev.ko_probability(min_d, max_d, defender_cur_hp, n_hits=move.expected_hits)

                if ev.full_hp_damage_halved(defender):
                    dmg_frac *= 0.5
                    ko_prob *= 0.5

                lethal_roll = max_d >= defender_cur_hp
                if ev.survives_as_lethal_hit(attacker, defender, move, lethal_roll):
                    ko_prob *= 0.05  # they'll survive at 1 HP / disguise pops instead of fainting

                mult = defender.damage_multiplier(move)
                if endgame_mult > 1.0:
                    ko_prob = min(1.0, ko_prob * endgame_mult)

                cand.add(weights, "offense", "expected_damage_frac", dmg_frac)
                cand.add(weights, "offense", "ko_probability", ko_prob)
                if move.type in (attacker.type_1, attacker.type_2):
                    cand.add(weights, "offense", "stab_bonus", 1.0)
                if mult >= 2.0:
                    cand.add(weights, "offense", "super_effective_bonus", 1.0)
                if move.expected_hits > 1.4:
                    cand.add(weights, "offense", "multi_hit_reliability", 1.0)
                if move.recoil:
                    cand.add(weights, "offense", "recoil_penalty", move.recoil)
                if move.accuracy and move.accuracy < 1.0:
                    cand.add(weights, "offense", "accuracy_discount", (1.0 - move.accuracy))
                    cand.add(weights, "risk", "miss_penalty", (1.0 - move.accuracy))

                priority = ev.effective_priority(move, attacker)
                if priority > 0:
                    cand.add(weights, "offense", "priority_bonus", min(priority, 3) / 3.0)

                moves_first = ev.we_move_first(battle, move, opp_move_priority_guess=0)
                if not moves_first:
                    _, threat_ko = estimate_incoming_threat(battle, cache, turn_stats)
                    if threat_ko > 0.3:
                        # We might not survive to land this hit at all - discount it.
                        cand.add(weights, "risk", "variance_discount", threat_ko * 0.5)

                cand.desc = f"{cand.desc}[{ev.damage_band(dmg_frac)}]"

    # --- Status moves ---
    if move.status is not None:
        status_name = move.status.name
        blocked, reason = ev.status_blocked(battle, move, attacker, defender)
        clause_blocks = (
            (status_name == "SLP" and sleep_clause_active(clauses) and opponent_has_sleeping_pokemon(battle.opponent_team))
            or (status_name == "FRZ" and "freeze_clause" in clauses)
        )
        if blocked or clause_blocks:
            cand.add(weights, "status", "clause_blocked_penalty" if clause_blocks else "status_immunity_penalty", 1.0)
        elif ev.status_move_blocked(defender):
            cand.add(weights, "status", "status_immunity_penalty", 1.0)
        elif ev.target_ability_wants_status(defender):
            cand.add(weights, "status", "guts_synergy_penalty", 1.0)
        else:
            value_key = {
                "PAR": "paralyze_value", "BRN": "burn_value", "PSN": "poison_value",
                "TOX": "toxic_value", "SLP": "sleep_value", "FRZ": "freeze_value",
            }.get(status_name)
            if value_key:
                cand.add(weights, "status", value_key, 1.0)

    # --- Self-targeted stat boosts ---
    if move.target == Target.SELF and move.boosts:
        net = sum(v for v in move.boosts.values() if v > 0)
        current_total = sum(attacker.boosts.get(k, 0) for k in move.boosts)
        overcap = max(0, current_total)
        cand.add(weights, "setup", "boost_stage_value", net)
        if overcap >= 4:
            cand.add(weights, "setup", "overcap_penalty", overcap - 3)
        if "spe" in move.boosts:
            cand.add(weights, "setup", "speed_control_value", 1.0)
        threat_frac, threat_ko = estimate_incoming_threat(battle, cache, turn_stats)
        if threat_ko < 0.15:
            cand.add(weights, "setup", "setup_safety_bonus", 1.0)
        else:
            cand.add(weights, "risk", "variance_discount", threat_ko)

    # --- Hazards ---
    if move.side_condition is not None and move.target == Target.FOE_SIDE:
        existing = battle.opponent_side_conditions.get(move.side_condition, 0)
        cand.add(weights, "hazards", "hazard_set_value", 1.0)
        if existing:
            cand.add(weights, "hazards", "hazard_layer_diminish", existing)
    if move.id in HAZARD_REMOVAL_MOVE_IDS and battle.side_conditions:
        n_hazards = sum(1 for sc in battle.side_conditions if sc in HAZARD_SIDE_CONDITIONS)
        if n_hazards:
            cand.add(weights, "hazards", "hazard_removal_value", n_hazards)

    # --- Screens / Tailwind / other ally-side conditions ---
    if move.side_condition is not None and move.target == Target.ALLY_SIDE:
        turns_left = ev.side_condition_turns_left(battle, move.side_condition, is_ours=True)
        if turns_left <= 1:  # about to expire (or not up at all) - worth (re)setting
            cand.add(weights, "field", "field_synergy_bonus", 1.0)
        else:
            cand.add(weights, "field", "weather_mismatch_penalty", 1.0)  # redundant, still active

    # --- Field (weather/terrain) ---
    if move.weather is not None or move.terrain is not None:
        current_field = ev.field_turns_left(battle)
        if move.weather is not None:
            redundant = current_field.weather_name == move.weather.name and current_field.weather_turns_left > 2
            if not redundant:
                cand.add(weights, "field", "weather_setup_value", 1.0)
            else:
                cand.add(weights, "field", "weather_mismatch_penalty", 1.0)
        if move.terrain is not None:
            redundant = current_field.terrain_name == move.terrain.name and current_field.terrain_turns_left > 2
            if not redundant:
                cand.add(weights, "field", "terrain_setup_value", 1.0)
            else:
                cand.add(weights, "field", "weather_mismatch_penalty", 1.0)

    # --- Pivoting ---
    if move.self_switch:
        cand.add(weights, "switch", "pivot_value", 1.0)

    # --- Residual costs already on the table (drain/heal are upside, minor) ---
    if move.heal:
        cand.add(weights, "defense", "residual_damage_penalty", -move.heal)  # heal is negative "damage"

    # --- Tera adjustment ---
    # Terastallizing does NOT change a move's type or the defender's typing;
    # it only changes the *user's* own typing (to a single type) and hence
    # its own STAB eligibility and what it resists. The one exception is
    # Tera Blast / Tera Starstorm, whose move type becomes the tera type.
    if tera:
        tera_type = attacker.tera_type
        if tera_type is not None:
            chart = GenData.from_gen(battle.gen).type_chart
            gain = 0.0

            was_stab = move.type in (attacker.type_1, attacker.type_2)
            now_stab = move.type == tera_type
            same_type_tera = tera_type in (attacker.type_1, attacker.type_2)
            if now_stab and not was_stab:
                gain += 1.0  # brand-new STAB on this move
            elif now_stab and was_stab and same_type_tera:
                gain += 0.4  # same-type tera: STAB goes from 1.5x to 2x
            elif was_stab and not now_stab:
                gain -= 1.0  # tera-ing away costs this move its STAB

            if move.category != MoveCategory.STATUS and move.id in ("terablast", "terastarstorm"):
                old_mult = defender.damage_multiplier(move)
                new_mult = tera_type.damage_multiplier(defender.type_1, defender.type_2, type_chart=chart)
                gain += new_mult - old_mult

            if gain > 0:
                cand.add(weights, "tera", "tera_offense_gain", gain)

            # Defensive gain: does swapping to a single tera type reduce the
            # worst-case incoming hit from the opponent's own typing (a
            # STAB proxy, since we usually don't know their exact moves)?
            opp_types = [defender.type_1] + ([defender.type_2] if defender.type_2 else [])
            old_defense_mult = max(t.damage_multiplier(attacker.type_1, attacker.type_2, type_chart=chart) for t in opp_types)
            new_defense_mult = max(t.damage_multiplier(tera_type, None, type_chart=chart) for t in opp_types)
            defense_gain = old_defense_mult - new_defense_mult
            if defense_gain > 0:
                cand.add(weights, "tera", "tera_defense_gain", defense_gain)

            if wincon_id is not None and ev.get_identifier(battle, attacker) != wincon_id:
                cand.add(weights, "tera", "tera_save_for_wincon_penalty", 1.0)
        if battle.turn <= 2:
            cand.add(weights, "tera", "tera_early_discount", 1.0)

    return cand


def score_switch(
    battle,
    candidate_mon: Pokemon,
    weights: WeightVector,
    cache: ev.DamageCache,
    turn_stats: TurnStats,
    endgame_mult: float,
    wincon_id: Optional[str],
    locked_opponent_move: Optional[Move],
) -> Candidate:
    opp = battle.opponent_active_pokemon
    desc = f"switch:{candidate_mon.species}"
    cand = Candidate(order=None, score=0.0, desc=desc)

    ev.ensure_stats(battle, candidate_mon)

    if opp is None:
        # Nothing revealed yet on the opponent's side - this is the very
        # first lead choice of the battle (both sides choose a lead before
        # either "|switch|" is broadcast). Fall back to an aggregate
        # matchup against whatever team preview has shown us, same
        # heuristic as DecisionEngine.teampreview.
        revealed = list(battle.teampreview_opponent_team) or list(battle.opponent_team.values())
        if revealed:
            agg = 0.0
            for o in revealed:
                agg += max(
                    o.damage_multiplier(candidate_mon.type_1),
                    o.damage_multiplier(candidate_mon.type_2) if candidate_mon.type_2 else 0.0,
                )
                agg -= 0.5 * max(
                    candidate_mon.damage_multiplier(o.type_1),
                    candidate_mon.damage_multiplier(o.type_2) if o.type_2 else 0.0,
                )
            cand.add(weights, "switch", "matchup_gain", agg / len(revealed))
        cand.add(weights, "switch", "momentum_penalty", 1.0)
        return cand

    ev.ensure_stats(battle, opp)

    # Type matchup: how safe is candidate_mon defensively, and how well does
    # it threaten back offensively. Both sides use a STAB-only proxy (each
    # side's own types stand in for their likely attacks) since we rarely
    # know the opponent's exact moveset before it's revealed.
    #
    # Pokemon.damage_multiplier(t) always answers "how effective is a move
    # of type t against *this* Pokemon" - i.e. it's inherently a defensive
    # lookup. So incoming damage uses candidate_mon.damage_multiplier(opp's
    # types), while outgoing damage must use opp.damage_multiplier(candidate
    # _mon's types) - the same defensive lookup, just from the other side.
    opp_types = [opp.type_1] + ([opp.type_2] if opp.type_2 else [])
    my_types = [candidate_mon.type_1] + ([candidate_mon.type_2] if candidate_mon.type_2 else [])

    incoming_mult = max(
        (0.0 if special_cases.ability_grants_type_immunity(candidate_mon.ability, t.name) else candidate_mon.damage_multiplier(t))
        for t in opp_types
    )
    outgoing_mult = max(
        (0.0 if special_cases.ability_grants_type_immunity(opp.ability, t.name) else opp.damage_multiplier(t))
        for t in my_types
    )
    matchup_gain = outgoing_mult - incoming_mult
    cand.add(weights, "switch", "matchup_gain", matchup_gain)
    cand.add_switch(weights, opp.type_1.name, candidate_mon.type_1.name, 1.0)

    if locked_opponent_move is not None:
        rng = ev.compute_damage_range(battle, opp, candidate_mon, locked_opponent_move, cache, turn_stats)
        if rng:
            max_hp = candidate_mon.stats.get("hp") or candidate_mon.max_hp or 1
            frac = rng[1] / max_hp
            cand.add(weights, "switch", "matchup_gain", -frac * 2.0)  # extra confidence penalty if the locked move hits hard

    prediction = ev.predict_hazard_chip(battle, battle.side_conditions, candidate_mon)
    if prediction.expected_hp_frac_loss:
        cand.add(weights, "switch", "hazard_entry_penalty", prediction.expected_hp_frac_loss * 4)

    cand.add(weights, "switch", "momentum_penalty", 1.0)

    if is_endgame(battle):
        if wincon_id is not None and ev.get_identifier(battle, candidate_mon) == wincon_id:
            if incoming_mult >= 2.0:
                cand.add(weights, "switch", "endgame_lock_penalty", 1.0)
            else:
                cand.add(weights, "switch", "wincon_preservation_bonus", 1.0)

    my_speed = ev.effective_speed(battle, candidate_mon, is_ours=True)
    opp_speed = ev.effective_speed(battle, opp, is_ours=False)
    if my_speed > opp_speed and outgoing_mult >= 2.0:
        cand.add(weights, "switch", "revenge_kill_bonus", 1.0)

    return cand


class DecisionEngine:
    def __init__(self, config, weights: WeightVector):
        self.config = config
        self.weights = weights
        self.rng = random.Random(config.seed)

    def choose_move(self, battle, log: TrainingLog, cache: ev.DamageCache, turn_stats: TurnStats):
        from pokemon_bot.knowledge.clauses import parse_clauses

        clauses = parse_clauses(battle.rules)
        endgame_mult = 1.4 if is_endgame(battle) else 1.0
        wincon_id = identify_wincon(battle)

        candidates: List[Candidate] = []

        if battle.available_moves and battle.active_pokemon is not None:
            for move in battle.available_moves:
                cand = score_move(battle, move, self.weights, cache, turn_stats, clauses, endgame_mult, wincon_id, tera=False)
                cand.order = SingleBattleOrder(move)
                candidates.append(cand)

                if (
                    battle.can_tera
                    and not battle.used_tera
                    and battle.turn >= self.config.tera_min_turn
                    and move.category != MoveCategory.STATUS
                ):
                    tera_cand = score_move(battle, move, self.weights, cache, turn_stats, clauses, endgame_mult, wincon_id, tera=True)
                    tera_gain = tera_cand.score - cand.score
                    if tera_gain >= self.config.tera_score_threshold:
                        tera_cand.order = SingleBattleOrder(move, terastallize=True)
                        candidates.append(tera_cand)

        if battle.available_switches:
            locked_move = is_choice_locked(battle.opponent_active_pokemon) if battle.opponent_active_pokemon else None
            for mon in battle.available_switches:
                cand = score_switch(battle, mon, self.weights, cache, turn_stats, endgame_mult, wincon_id, locked_move)
                cand.order = SingleBattleOrder(mon)
                candidates.append(cand)

        if not candidates:
            return DefaultBattleOrder()

        chosen = self._select(candidates)
        record = log.new_turn(battle.turn, chosen.desc)
        for (category, feature), magnitude in chosen.contributions.items():
            record.add(category, feature, magnitude)
        for opponent_type, my_type, magnitude in chosen.switch_contributions:
            record.add_switch(opponent_type, my_type, magnitude)
        return chosen.order

    def _select(self, candidates: List[Candidate]) -> Candidate:
        candidates.sort(key=lambda c: c.score, reverse=True)
        if self.rng.random() < self.weights.epsilon:
            top_k = candidates[: min(3, len(candidates))]
            return self.rng.choice(top_k)
        return candidates[0]

    def teampreview(self, battle) -> str:
        opponent_species = [p.species for p in battle.teampreview_opponent_team]
        archetype, _ = guess_archetype(opponent_species)

        scored = []
        for i, mon in enumerate(battle.team.values(), start=1):
            score = 0.0
            for opp in battle.teampreview_opponent_team:
                score += max(
                    opp.damage_multiplier(mon.type_1),
                    opp.damage_multiplier(mon.type_2) if mon.type_2 else 0.0,
                )
                score -= 0.5 * max(
                    mon.damage_multiplier(opp.type_1),
                    mon.damage_multiplier(opp.type_2) if opp.type_2 else 0.0,
                )
            score += self._archetype_lead_bonus(archetype, mon)
            scored.append((score, i))
        scored.sort(key=lambda t: t[0], reverse=True)
        order = [i for _, i in scored]
        for i in order:
            list(battle.team.values())[i - 1]._selected_in_teampreview = True
        return "/team " + "".join(str(i) for i in order)

    @staticmethod
    def _archetype_lead_bonus(archetype: str, mon: Pokemon) -> float:
        """Nudges lead choice toward whichever of our own Pokemon best
        answers the guessed opponent team archetype, using the same
        role-hint tags as the archetype guesser itself."""
        from pokemon_bot.knowledge.sets import get_role_tags

        tags = get_role_tags(mon.species)
        if archetype == "hyper_offense" and ({"wall", "physical_wall", "special_wall"} & tags):
            return 1.5
        if archetype == "stall" and ({"setup_sweeper", "wincon"} & tags):
            return 1.5
        if archetype == "weather" and "weather_setter" in tags:
            return 1.0
        if archetype == "trick_room" and mon.base_stats["spe"] >= 100:
            return 1.0  # fast: wants to act before a Trick Room reverses turn order
        return 0.0
