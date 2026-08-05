"""On-load hook: an optional extension point run once at startup.

Set `on_load_hook` in the config to the dotted path of a callable, e.g.
"my_extensions.startup:register", and it will be imported and called with
(config, weights) before the bot connects to any server. Use this to wire
in custom logging sinks, alerting, extra weight seeding, etc. without
touching pokemon_bot's own source.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger("pokemon_bot.hooks")


def run_on_load_hook(dotted_path: str, config, weights) -> None:
    module_path, _, attr = dotted_path.partition(":")
    if not attr:
        module_path, _, attr = dotted_path.rpartition(".")
    if not module_path or not attr:
        raise ValueError(
            f"on_load_hook '{dotted_path}' must look like 'package.module:callable' "
            "or 'package.module.callable'"
        )
    module = importlib.import_module(module_path)
    hook = getattr(module, attr)
    logger.info("Running on-load hook %s", dotted_path)
    hook(config, weights)
