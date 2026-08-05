"""The bot's learned evaluation function.

Design: `score = default_prior + delta`, where `delta` is what gets trained.
Keeping hand-tuned competitive priors (`default_prior`) separate from the
learned `delta` means:
  * the bot plays like it has real domain knowledge from turn one,
  * training can only ever nudge that knowledge, never erase it,
  * the "L2 pull-to-zero" regularizer has an unambiguous target: zero on
    the delta, not on the (meaningless-to-zero) absolute weight.

Confidence gating: a feature that has fired once shouldn't swing as hard as
one that has fired five hundred times. Each feature tracks a visit count and
scales its effective learning rate by visits / (visits + confidence_k), a
smooth 0->1 ramp (Bayesian-ish shrinkage) instead of a hard on/off threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from pokemon_bot.infra.atomic_io import atomic_write_json, read_json

# --- Per-category default priors -------------------------------------------------
# These encode ordinary competitive-battling judgment. They are the floor the
# bot starts from; learning only ever perturbs them via `delta`.

CATEGORY_DEFAULTS: Dict[str, Dict[str, float]] = {
    "offense": {
        "expected_damage_frac": 6.0,
        "ko_probability": 10.0,
        "stab_bonus": 1.0,
        "super_effective_bonus": 2.0,
        "priority_bonus": 1.5,
        "multi_hit_reliability": 0.5,
        "recoil_penalty": -1.5,
        "accuracy_discount": -2.0,
    },
    "defense": {
        "incoming_damage_frac": -6.0,
        "ohko_risk": -12.0,
        "resisted_bonus": 1.0,
        "hazard_chip_penalty": -1.0,
        "residual_damage_penalty": -1.5,
    },
    "status": {
        "paralyze_value": 2.5,
        "burn_value": 2.5,
        "poison_value": 1.5,
        "toxic_value": 2.0,
        "sleep_value": 3.5,
        "freeze_value": 3.0,
        "confusion_value": 1.0,
        "status_immunity_penalty": -6.0,
        "redundant_status_penalty": -8.0,
        "clause_blocked_penalty": -9.0,
        "guts_synergy_penalty": -3.0,
    },
    "setup": {
        "boost_stage_value": 1.4,
        "speed_control_value": 2.0,
        "setup_safety_bonus": 1.0,
        "overcap_penalty": -1.2,
    },
    "hazards": {
        "hazard_set_value": 2.0,
        "hazard_layer_diminish": -0.6,
        "hazard_removal_value": 2.5,
    },
    "field": {
        "weather_setup_value": 1.5,
        "terrain_setup_value": 1.5,
        "field_synergy_bonus": 1.0,
        "weather_mismatch_penalty": -1.0,
    },
    "switch": {
        "pivot_value": 1.0,
        "momentum_penalty": -1.5,
        "matchup_gain": 3.0,
        "hazard_entry_penalty": -1.0,
        "endgame_lock_penalty": -4.0,
        "wincon_preservation_bonus": 3.0,
        "revenge_kill_bonus": 2.5,
    },
    "tera": {
        "tera_offense_gain": 3.0,
        "tera_defense_gain": 3.0,
        "tera_save_for_wincon_penalty": -2.0,
        "tera_early_discount": -1.0,
    },
    "risk": {
        "variance_discount": -1.0,
        "miss_penalty": -3.0,
        "sub_break_risk_penalty": -1.0,
    },
}

# Learned bonus per (opponent primary type, our candidate switch-in primary
# type), *in addition* to the real type-chart matchup computed at eval time.
# Starts at zero everywhere - purely empirical, no baked-in prior - since the
# raw type chart is already handled deterministically by the evaluator.
_ALL_TYPES = [
    "BUG", "DARK", "DRAGON", "ELECTRIC", "FAIRY", "FIGHTING", "FIRE", "FLYING",
    "GHOST", "GRASS", "GROUND", "ICE", "NORMAL", "POISON", "PSYCHIC", "ROCK",
    "STEEL", "WATER",
]


@dataclass
class _Feature:
    delta: float = 0.0
    visits: int = 0

    def to_dict(self) -> dict:
        return {"delta": self.delta, "visits": self.visits}

    @classmethod
    def from_dict(cls, d: dict) -> "_Feature":
        return cls(delta=float(d.get("delta", 0.0)), visits=int(d.get("visits", 0)))


@dataclass
class WeightVector:
    learning_rate: float
    l2_lambda: float
    confidence_k: float
    epsilon: float
    epsilon_decay: float
    epsilon_min: float
    _features: Dict[Tuple[str, str], _Feature] = field(default_factory=dict)
    _switch_matrix: Dict[Tuple[str, str], _Feature] = field(default_factory=dict)
    total_battles_trained: int = 0

    # --- reading ---
    def value(self, category: str, feature: str) -> float:
        default = CATEGORY_DEFAULTS.get(category, {}).get(feature, 0.0)
        f = self._features.get((category, feature))
        return default + (f.delta if f else 0.0)

    def switch_bonus(self, opponent_type: str, my_type: str) -> float:
        f = self._switch_matrix.get((opponent_type.upper(), my_type.upper()))
        return f.delta if f else 0.0

    # --- exploration/exploitation dial ---
    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # --- training ---
    def update(self, category: str, feature: str, credit: float, magnitude: float = 1.0) -> None:
        key = (category, feature)
        f = self._features.setdefault(key, _Feature())
        f.visits += 1
        confidence = f.visits / (f.visits + self.confidence_k)
        effective_lr = self.learning_rate * confidence
        f.delta += effective_lr * credit * magnitude
        f.delta -= self.l2_lambda * f.delta  # pull-to-zero regularizer

    def update_switch_matrix(self, opponent_type: str, my_type: str, credit: float, magnitude: float = 1.0) -> None:
        key = (opponent_type.upper(), my_type.upper())
        f = self._switch_matrix.setdefault(key, _Feature())
        f.visits += 1
        confidence = f.visits / (f.visits + self.confidence_k)
        effective_lr = self.learning_rate * confidence
        f.delta += effective_lr * credit * magnitude
        f.delta -= self.l2_lambda * f.delta

    def register_battle_trained(self) -> None:
        self.total_battles_trained += 1

    # --- persistence ---
    def to_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "l2_lambda": self.l2_lambda,
            "confidence_k": self.confidence_k,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
            "total_battles_trained": self.total_battles_trained,
            "features": {
                f"{cat}::{feat}": v.to_dict() for (cat, feat), v in self._features.items()
            },
            "switch_matrix": {
                f"{opp}::{mine}": v.to_dict() for (opp, mine), v in self._switch_matrix.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict, *, learning_rate: float, l2_lambda: float, confidence_k: float,
                  epsilon_start: float, epsilon_decay: float, epsilon_min: float) -> "WeightVector":
        wv = cls(
            learning_rate=learning_rate,
            l2_lambda=l2_lambda,
            confidence_k=confidence_k,
            epsilon=d.get("epsilon", epsilon_start),
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            total_battles_trained=int(d.get("total_battles_trained", 0)),
        )
        for key, val in d.get("features", {}).items():
            cat, feat = key.split("::", 1)
            wv._features[(cat, feat)] = _Feature.from_dict(val)
        for key, val in d.get("switch_matrix", {}).items():
            opp, mine = key.split("::", 1)
            wv._switch_matrix[(opp, mine)] = _Feature.from_dict(val)
        return wv

    def top_features(self, n: int = 10) -> List[Tuple[str, str, float, int]]:
        rows = [
            (cat, feat, self.value(cat, feat), f.visits)
            for (cat, feat), f in self._features.items()
        ]
        rows.sort(key=lambda r: abs(r[2]), reverse=True)
        return rows[:n]


def load_weights(path: str, config) -> WeightVector:
    p = Path(path)
    if config.reset_weights or not p.exists():
        return WeightVector(
            learning_rate=config.learning_rate,
            l2_lambda=config.l2_lambda,
            confidence_k=config.confidence_k,
            epsilon=config.epsilon_start,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
        )
    data = read_json(p, default=None)
    if data is None:
        return WeightVector(
            learning_rate=config.learning_rate,
            l2_lambda=config.l2_lambda,
            confidence_k=config.confidence_k,
            epsilon=config.epsilon_start,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
        )
    return WeightVector.from_dict(
        data,
        learning_rate=config.learning_rate,
        l2_lambda=config.l2_lambda,
        confidence_k=config.confidence_k,
        epsilon_start=config.epsilon_start,
        epsilon_decay=config.epsilon_decay,
        epsilon_min=config.epsilon_min,
    )


def save_weights(path: str, weights: WeightVector) -> None:
    atomic_write_json(Path(path), weights.to_dict())
