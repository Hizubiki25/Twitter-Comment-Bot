"""Post-battle outcome attribution and weight training.

This is a Monte-Carlo, reward-weighted feature-usage update (similar in
spirit to REINFORCE with a discounted return): the battle's final outcome
(+1 win / -1 loss / 0 tie) is propagated backward turn-by-turn with a decay
factor, so the decisions made closer to the end of the battle - which are
less confounded by everything that happened afterward - get more credit or
blame than early-game decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from pokemon_bot.learning.weights import WeightVector


@dataclass
class DecisionRecord:
    turn: int
    action_desc: str
    feature_contributions: Dict[Tuple[str, str], float] = field(default_factory=dict)
    switch_contributions: List[Tuple[str, str, float]] = field(default_factory=list)

    def add(self, category: str, feature: str, magnitude: float) -> None:
        key = (category, feature)
        self.feature_contributions[key] = self.feature_contributions.get(key, 0.0) + magnitude

    def add_switch(self, opponent_type: str, my_type: str, magnitude: float) -> None:
        self.switch_contributions.append((opponent_type, my_type, magnitude))


class TrainingLog:
    """Collected during one battle by the decision engine, then consumed
    exactly once by attribute_and_train() after the battle ends."""

    def __init__(self, battle_tag: str):
        self.battle_tag = battle_tag
        self.decisions: List[DecisionRecord] = []

    def new_turn(self, turn: int, action_desc: str) -> DecisionRecord:
        record = DecisionRecord(turn=turn, action_desc=action_desc)
        self.decisions.append(record)
        return record


def outcome_value(result: str) -> float:
    return {"win": 1.0, "loss": -1.0, "tie": 0.0}.get(result, 0.0)


def attribute_and_train(
    weights: WeightVector,
    log: "TrainingLog",
    result: str,
    credit_decay: float,
) -> Dict[str, float]:
    """Applies confidence-gated, L2-regularized updates to `weights` in
    place. Returns a small stats dict for logging.
    """
    outcome = outcome_value(result)
    if outcome == 0.0 or not log.decisions:
        weights.decay_epsilon()
        weights.register_battle_trained()
        return {"outcome": outcome, "decisions_trained": 0, "credit_total": 0.0}

    multiplier = 1.0
    credit_total = 0.0
    decisions_trained = 0
    for record in reversed(log.decisions):
        credit = outcome * multiplier
        for (category, feature), magnitude in record.feature_contributions.items():
            weights.update(category, feature, credit=credit, magnitude=magnitude)
        for opponent_type, my_type, magnitude in record.switch_contributions:
            weights.update_switch_matrix(opponent_type, my_type, credit=credit, magnitude=magnitude)
        credit_total += abs(credit)
        decisions_trained += 1
        multiplier *= credit_decay

    weights.decay_epsilon()
    weights.register_battle_trained()
    return {
        "outcome": outcome,
        "decisions_trained": decisions_trained,
        "credit_total": credit_total,
    }
