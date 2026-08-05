"""The poke-env Player subclass that ties together the decision engine,
learning, logging, watchdogs, and rate-limit guard into one bot.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from poke_env.battle.double_battle import DoubleBattle
from poke_env.player.player import Player
from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import (
    LocalhostServerConfiguration,
    ServerConfiguration,
    ShowdownServerConfiguration,
)
from poke_env.teambuilder.teambuilder import Teambuilder

from pokemon_bot.config import BotConfig
from pokemon_bot.engine.decisions import DecisionEngine, remaining_count
from pokemon_bot.engine.evaluator import DamageCache
from pokemon_bot.infra.ratelimit import RateLimitGuard, install_popup_watcher
from pokemon_bot.infra.results_store import BattleLogBuffer, ResultsStore
from pokemon_bot.infra.watchdog import BattleWatchdogRegistry, TurnStats
from pokemon_bot.learning.trainer import TrainingLog, attribute_and_train
from pokemon_bot.learning.weights import WeightVector, save_weights

logger = logging.getLogger("pokemon_bot.player")


def resolve_server_configuration(config: BotConfig) -> ServerConfiguration:
    if config.server == "showdown":
        return ShowdownServerConfiguration
    if config.server == "localhost":
        return LocalhostServerConfiguration
    return ServerConfiguration(
        websocket_url=config.websocket_url or config.server,
        authentication_url=config.authentication_url or ShowdownServerConfiguration.authentication_url,
    )


class LearningBattleBot(Player):
    def __init__(
        self,
        config: BotConfig,
        weights: WeightVector,
        weights_path: str,
        results_store: ResultsStore,
        rate_guard: RateLimitGuard,
        teambuilder: Optional[Teambuilder],
    ):
        account_configuration = (
            AccountConfiguration(config.username, config.password) if config.username else None
        )
        super().__init__(
            account_configuration=account_configuration,
            battle_format=config.battle_format,
            max_concurrent_battles=config.max_concurrent_battles,
            save_replays=config.replay_dir if config.save_replays else False,
            server_configuration=resolve_server_configuration(config),
            start_timer_on_battle_start=config.force_timer_on,
            team=teambuilder,
            accept_open_team_sheet=config.accept_open_team_sheet,
            avatar=config.avatar,
            log_level=getattr(logging, config.poke_env_log_level.upper(), logging.WARNING),
        )
        self.config = config
        self.weights = weights
        self.weights_path = weights_path
        self.results_store = results_store
        self.rate_guard = rate_guard
        self.decision_engine = DecisionEngine(config, weights)
        self.turn_stats = TurnStats()
        self._battle_state: dict = {}
        self._weights_lock = asyncio.Lock()
        self.watchdog = BattleWatchdogRegistry(config.battle_watchdog_seconds, self.ps_client.send_message)
        self.watchdog.start()
        install_popup_watcher(self.ps_client.logger, rate_guard)

    # --- per-battle state ---
    def _state_for(self, battle) -> dict:
        tag = battle.battle_tag
        state = self._battle_state.get(tag)
        if state is None:
            state = {
                "log": TrainingLog(tag),
                "cache": DamageCache(),
                "buffer": BattleLogBuffer(tag),
                "start_time": time.monotonic(),
                "timer_sent_turns": set(),
            }
            self._battle_state[tag] = state
        return state

    # --- poke-env hooks ---
    def choose_move(self, battle):
        return self._choose_move_async(battle)

    async def _choose_move_async(self, battle):
        state = self._state_for(battle)
        self.watchdog.touch(battle.battle_tag)

        if isinstance(battle, DoubleBattle):
            logger.warning(
                "Battle %s is a doubles/VGC battle; this engine is built for singles - "
                "falling back to a random legal move.",
                battle.battle_tag,
            )
            return self.choose_random_move(battle)

        if self.config.force_timer_on and battle.turn in (1, 10) and battle.turn not in state["timer_sent_turns"]:
            state["timer_sent_turns"].add(battle.turn)
            try:
                await self.ps_client.send_message("/timer on", battle.battle_tag)
            except Exception:
                logger.debug("Could not re-assert /timer on for %s", battle.battle_tag, exc_info=True)

        start = time.perf_counter()
        try:
            order = self.decision_engine.choose_move(battle, state["log"], state["cache"], self.turn_stats)
        except Exception:
            logger.exception("Decision engine failed on turn %d of %s; using default order", battle.turn, battle.battle_tag)
            order = self.choose_default_move()
        self.turn_stats.record_latency(time.perf_counter() - start)

        state["buffer"].log_turn(battle.turn, self._summarize_turn(battle, order))
        return order

    def teampreview(self, battle):
        try:
            return self.decision_engine.teampreview(battle)
        except Exception:
            logger.exception("Teampreview logic failed for %s; falling back to random order", battle.battle_tag)
            return self.random_teampreview(battle)

    def _summarize_turn(self, battle, order) -> str:
        try:
            desc = order.message
        except Exception:
            desc = str(order)
        my_mon = battle.active_pokemon
        opp_mon = battle.opponent_active_pokemon
        my_info = f"{getattr(my_mon, 'species', '?')}@{getattr(my_mon, 'current_hp_fraction', 0):.0%}"
        opp_info = f"{getattr(opp_mon, 'species', '?')}@{getattr(opp_mon, 'current_hp_fraction', 0):.0%}"
        return f"chose={desc} | us={my_info} opp={opp_info}"

    def _battle_finished_callback(self, battle) -> None:
        asyncio.ensure_future(self._finish_battle(battle))

    async def _finish_battle(self, battle) -> None:
        tag = battle.battle_tag
        state = self._battle_state.get(tag)
        self.watchdog.forget(tag)
        if state is None:
            return

        result = "win" if battle.won else ("loss" if battle.lost else "tie")
        duration = time.monotonic() - state["start_time"]

        async with self._weights_lock:
            train_stats = attribute_and_train(self.weights, state["log"], result, self.config.credit_decay)
            save_weights(self.weights_path, self.weights)

        row = {
            "timestamp": time.time(),
            "battle_tag": tag,
            "format": battle.format,
            "opponent": battle.opponent_username,
            "result": result,
            "turns": battle.turn,
            "our_remaining": remaining_count(battle.team),
            "opp_remaining": remaining_count(battle.opponent_team),
            "epsilon": round(self.weights.epsilon, 4),
            "tera_used": battle.used_tera,
            "duration_seconds": round(duration, 2),
        }
        await self.results_store.record_result(row)

        header = {
            "result": result,
            "opponent": battle.opponent_username,
            "format": battle.format,
            "turns": battle.turn,
            "training": train_stats,
            "turn_perf": self.turn_stats.summary(),
        }
        await self.results_store.write_battle_log(state["buffer"], header)
        self._battle_state.pop(tag, None)
        logger.info(
            "Battle %s finished: %s vs %s in %d turns (%s)",
            tag, result, battle.opponent_username, battle.turn, self.turn_stats.summary(),
        )
