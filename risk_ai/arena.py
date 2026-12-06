"""Agents, mixed-model matches, and replay generation."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Protocol, Sequence

from .game import ACTIONS, Game
from .heuristic import action_scores


class Agent(Protocol):
    name: str

    def choose_actions(self, games: Sequence[Game], rng: Random) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class BaselineAgent:
    name: str

    def choose_actions(self, games: Sequence[Game], rng: Random) -> list[int]:
        actions = []
        for game in games:
            legal = game.legal_actions()
            if self.name == "random" or len(legal) == 1:
                actions.append(rng.choice(legal))
                continue
            scores = action_scores(game, legal)
            best = max(scores)
            actions.append(rng.choice([action for action, score in zip(legal, scores) if score == best]))
        return actions


def load_agent(spec: str | Path, device: str = "auto", *, greedy: bool = False) -> Agent:
    if spec in ("heuristic", "random"):
        return BaselineAgent(str(spec))

    from .model import load_model_agent

    return load_model_agent(Path(spec), device, greedy=greedy)


def dispatch(games: Sequence[Game], agents: Sequence[Agent], rng: Random) -> list[int]:
    """Run one inference batch per distinct controller at this decision point."""
    groups: dict[int, list[int]] = {}
    for index, agent in enumerate(agents):
        groups.setdefault(id(agent), []).append(index)
    decisions = [0] * len(games)
    for indices in groups.values():
        subset = [games[index] for index in indices]
        for index, action in zip(indices, agents[indices[0]].choose_actions(subset, rng)):
            decisions[index] = action
    return decisions


def play_game(
    agents: Sequence[Agent],
    *,
    seed: int = 0,
    initial_state: dict | None = None,
    record: bool = True,
    max_actions: int = 20_000,
    max_turns: int = 200,
) -> dict:
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    game = (
        Game(len(agents), seed=seed, max_turns=max_turns)
        if initial_state is None else _restore_state(initial_state, seed)
    )
    if len(agents) != game.players:
        raise ValueError("Provide one agent per player seat")
    rng = Random(seed)
    frames = [_initial_frame(game)] if record else []
    actions = 0
    while not game.done and actions < max_actions:
        _advance(game, agents[game.player], rng, frames if record else None)
        actions += 1
    result = _result(game, frames, actions, truncated=not game.done)
    result["agents"] = [agent.name for agent in agents]
    return result


def play_state(
    agent: Agent,
    state: dict | Game,
    *,
    seed: int = 0,
    until: str = "turn",
    max_actions: int = 250,
) -> dict:
    if until not in ("action", "phase", "turn", "game"):
        raise ValueError("until must be action, phase, turn, or game")
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    game = _restore_state(state, seed)
    phase = game.phase
    turn = game.turn, game.turn_player
    rng = Random(seed)
    frames = [_initial_frame(game)]
    actions = 0
    while not game.done and actions < max_actions:
        _advance(game, agent, rng, frames)
        actions += 1
        reached = (
            until == "action"
            or (until == "phase" and game.phase != phase)
            or (until == "turn" and (game.turn, game.turn_player) != turn)
        )
        if reached:
            return _result(game, frames, actions, truncated=False)
    return _result(game, frames, actions, truncated=not game.done)


def tournament(
    agents: Sequence[Agent],
    *,
    games: int = 12,
    parallel: int = 12,
    seed: int = 0,
    max_actions: int = 20_000,
    max_turns: int = 200,
) -> dict:
    if not 3 <= len(agents) <= 5:
        raise ValueError("The arena requires 3 to 5 player seats")
    if min(games, parallel, max_actions) < 1:
        raise ValueError("games, parallel, and max_actions must be positive")
    rng = Random(seed)
    players = len(agents)
    wins = [0] * players
    draws = 0
    outcomes: Counter[str] = Counter()
    details = []
    for batch_start in range(0, games, parallel):
        indices = list(range(batch_start, min(games, batch_start + parallel)))
        matches = [Game(players, seed=rng.getrandbits(64), max_turns=max_turns) for _ in indices]
        active = list(range(len(matches)))
        lengths = [0] * len(matches)
        for _ in range(max_actions):
            if not active:
                break
            controllers = [agents[(matches[index].player + indices[index]) % players] for index in active]
            decisions = dispatch([matches[index] for index in active], controllers, rng)
            for index, action in zip(active, decisions):
                matches[index].step(action)
                lengths[index] += 1
            active = [index for index in active if not matches[index].done]
        for index, game in enumerate(matches):
            winner = None if game.winner is None else (game.winner + indices[index]) % players
            outcome = game.outcome or "action_limit"
            outcomes[outcome] += 1
            if winner is None:
                draws += 1
            else:
                wins[winner] += 1
            details.append({"game": indices[index] + 1, "winner": winner, "outcome": outcome, "actions": lengths[index]})

    return {
        "games": games,
        "draws": draws,
        "outcomes": dict(outcomes),
        "agents": [
            {"name": agent.name, "wins": count, "win_rate": count / games}
            for agent, count in zip(agents, wins)
        ],
        "matches": details,
    }


def _initial_frame(game: Game) -> dict:
    return {"state": game.to_dict(include_rng=False), "actor": None, "action": None, "event": None}


def _advance(game: Game, agent: Agent, rng: Random, frames: list[dict] | None) -> None:
    actor = game.player
    action = agent.choose_actions([game], rng)[0]
    event = game.step(action)
    if frames is not None:
        frames.append({"state": game.to_dict(include_rng=False), "actor": actor, "action": ACTIONS[action].as_dict(), "event": event})


def _result(game: Game, frames: list[dict], actions: int, *, truncated: bool) -> dict:
    return {
        "state": game.to_dict(),
        "frames": frames,
        "winner": game.winner,
        "outcome": game.outcome,
        "truncated": truncated,
        "actions": actions,
    }


def _restore_state(state: dict | Game, seed: int) -> Game:
    if isinstance(state, Game):
        state = state.to_dict()
    return Game.from_dict(state, seed=None if "rng_state" in state else seed)
