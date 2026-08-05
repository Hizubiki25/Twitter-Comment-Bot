# pokemon_bot

A self-learning Pokemon Showdown battle bot built on [poke-env](https://github.com/hsahovic/poke-env).
It logs into an account, plays ladder/challenge battles with a weighted,
mechanics-aware decision engine, logs every battle, keeps a win/loss record,
and trains its own evaluation weights from the outcome of each battle.

Singles formats only (e.g. `gen9ou`, `gen9randombattle`). Doubles/VGC battles
are detected and fall back to a random legal move rather than being played
well - the decision engine below is written for 1v1 singles mechanics.

## Install

```bash
pip install -r pokemon_bot/requirements.txt
```

`poke-env` is the only hard dependency. `PyYAML` is optional, only needed if
you want a `.yaml` config file instead of `.json`.

## Quickstart

```bash
# 1. Validate everything (config, team, weights file) with no network calls:
python -m pokemon_bot --config pokemon_bot/examples/config.example.json --dry-run

# 2. Actually play 20 ladder games as a fresh guest account:
python -m pokemon_bot --config pokemon_bot/examples/config.example.json

# 3. Log into a real account (prefer env vars over putting a password in a file):
PS_USERNAME=myaccount PS_PASSWORD=mypassword \
  python -m pokemon_bot --format gen9ou --battles 50 --team pokemon_bot/examples/sample_team.txt
```

CLI flags always override the config file, which always overrides the
built-in defaults (`pokemon_bot/config.py`). Run `python -m pokemon_bot --help`
for the full flag list.

## Teams

Point `--team` (or `team_file` in config) at a plain text file containing
either the human-readable Showdown "Export" format (copy-paste from the
Teambuilder) or a packed team string - both are auto-detected. `--teams a.txt
b.txt ...` rotates between several teams, one per battle. Random Battle
formats need no team file at all.

## What "learning" means here

There's no neural net. The bot scores every legal move/switch/tera option
with a linear function: `hand-tuned competitive prior + learned delta`
(`pokemon_bot/learning/weights.py`). After each battle, the outcome
(win/loss/tie) is propagated backward through that battle's decisions with a
recency-decay (`credit_decay`), and each feature that contributed to a
decision gets nudged toward "do more of this" or "do less of this"
(`pokemon_bot/learning/trainer.py`). Two safeguards keep this from
overfitting to a handful of battles:

- **Confidence gating** - a feature's effective learning rate ramps up with
  how many times it's actually fired (`visits / (visits + confidence_k)`),
  so one weird game can't swing a barely-used feature hard.
- **L2 pull-to-zero** - the learned delta decays toward zero every update, so
  weights can't drift arbitrarily far from the hand-tuned prior they started
  from.

An epsilon-greedy **exploration/exploitation dial** (`epsilon_start` ->
`epsilon_min`, decaying `epsilon_decay` per battle) occasionally samples a
top-3 alternative instead of the argmax, so the bot keeps generating
training signal on lines it wouldn't otherwise pick. Weights persist to
`weights_file` (atomic JSON writes) and reload on the next run; `--reset-weights`
starts fresh.

## Decision engine coverage

Real gen9 mechanics come straight from poke-env: `poke_env.calc.damage_calc_gen9`
for damage rolls (abilities, items, weather, terrain, boosts already baked
in), `Pokemon.damage_multiplier` for the real type chart, and
`poke_env.stats.compute_raw_stats` for stat math. On top of that,
`pokemon_bot/engine` and `pokemon_bot/knowledge` add:

- KO-probability proxy over the real 16 damage rolls, damage banding, an
  HP-to-value curve, priority brackets (incl. Prankster/Gale Wings/Triage),
  hazard-chip prediction on switch-in, weather/terrain turn counters.
- Ability/item special cases: type-immunity abilities, status-immunity
  abilities, Sturdy/Focus Sash/Multiscale survival, Disguise, Wonder Guard,
  Good As Gold, powder-move immunity, choice-item lock detection.
- Clause-aware play (Sleep/Freeze Clause - won't throw away a turn trying to
  sleep a second target), Substitute/Taunt/Encore-aware scoring.
- Tera throttle: only offered as a candidate when its projected offense/
  defense gain clears `tera_score_threshold`, discounted on turn 1-2, and
  discouraged on a non-win-con while a win-con is still alive.
- Switch-response matrix: a learned (opponent-type x my-type) bonus layered
  on top of the real type chart, trained the same way as everything else.
- Archetype guessing and set/stat inference for the opponent (poke-env never
  learns the opponent's real EVs/nature, so `pokemon_bot/knowledge/sets.py`
  estimates a plausible spread from a small, editable role-hint table so the
  damage calculator has something to run on).
- Endgame awareness and a simple win-con tracker that discourages
  needlessly risking your best remaining attacker late in a close game.

None of this is exhaustive - `ROLE_HINTS` and the ability/item special-case
tables in `pokemon_bot/knowledge/` are intentionally small, readable seed
tables, not a full dex. Extend them freely.

## Ops features

- **Timer**: sends `/timer on` at battle start and again early on, so a
  timer an opponent (or a stale room state) turned off gets re-asserted.
- **Rate-limit handling**: a proactive limiter self-throttles to Showdown's
  documented ~12-searches-per-3-minutes ballpark *before* it ever happens,
  plus a reactive `logging.Handler` that watches for the server's own
  `|popup|` rate-limit/team-validation messages and imposes a cooldown.
- **Watchdog**: a stalled battle (no turn progress for `battle_watchdog_seconds`)
  gets `/forfeit`'d automatically rather than hanging the run.
- **Heartbeat**: a periodic log line with win/loss record, epsilon, and
  in-progress battle count, so a hung process is obvious.
- **Termination**: Ctrl+C finishes/forfeits in-flight battles and exits
  cleanly; a second Ctrl+C force-quits.
- **Per-battle logs** in `log_dir/<battle_tag>.log` (compact one-line-per-turn,
  with trimmed verbose detail); a `results_dir/win_loss.csv` (atomic writes)
  and `results_dir/summary.json`; `results_dir/patch_metadata.json` stamps
  every run with the bot/poke-env/git-commit versions that produced it.
- **Sandbox guardrails**: `sandbox_max_battles` caps `--battles`, and
  `sandbox_allow_real_server=false` refuses to connect to the real ladder.
- **`--dry-run`**: validates config/team/weights with zero network calls.
- **`on_load_hook`**: an optional `"module:callable"` run once at startup
  with `(config, weights)`, for custom extensions without touching this code.

## Known limitations (please read before relying on this in a tournament)

- Opponent EVs/IVs/nature are *never* known exactly - only estimated. Damage
  numbers against the opponent are therefore estimates, not certainties.
- poke-env's `damage_calc_gen9` itself skips a handful of edge cases (multi-
  hit moves are averaged, no Mega/Primal/Battle Bond/Parental Bond, a few
  move-specific mechanics) - see the module's own header comment.
- Substitute is approximated (capped damage credit) rather than tracked with
  its own HP pool, since poke-env doesn't expose that.
- Opponent Taunt/Encore/Disable are only respected when they land on *us*
  (poke-env's server-driven legal-move list already enforces that); the bot
  doesn't predict and play around an opponent's *un-revealed* moveset depth
  beyond the set-inference priors described above.
