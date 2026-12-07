"""Server-side matches between one human and a set of AI seats."""

from collections import OrderedDict
from dataclasses import dataclass, field
from random import Random
from threading import Lock
from uuid import uuid4

from .arena import Agent
from .board import TERRITORIES
from .game import ACTIONS, Game, move_amount

EVENT_LIMIT = 60
AI_BATCH_LIMIT = 256
MATCH_LIMIT = 64
CARD_SYMBOLS = ("circle", "triangle", "square")


class MatchNotFound(ValueError):
    """The match has expired or the server was restarted."""


class StaleMatch(ValueError):
    """The match advanced after the client read its position."""


@dataclass(slots=True)
class _Match:
    game: Game
    human_seat: int
    agent: Agent
    seed: int
    rng: Random
    revision: int = 0
    events: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)

    def snapshot(self, match_id: str) -> dict:
        game = self.game
        human_turn = not game.done and game.player == self.human_seat
        return {
            "id": match_id,
            "revision": self.revision,
            "human_seat": self.human_seat,
            "human_eliminated": game.phase not in ("claim", "setup") and self.human_seat not in game.owners,
            "agent": self.agent.name,
            "seed": self.seed,
            "state": game.to_dict(include_rng=False),
            "legal_actions": [_describe_action(game, action) for action in game.legal_actions()] if human_turn else [],
            "events": [_copy_event(event) for event in self.events],
            "paused": not game.done and not human_turn,
        }


class MatchStore:
    """Isolate browser sessions and serialize moves within each match."""

    def __init__(self, *, ai_batch_limit: int = AI_BATCH_LIMIT, max_matches: int = MATCH_LIMIT):
        if ai_batch_limit < 1 or max_matches < 1:
            raise ValueError("Match and AI action limits must be positive")
        self._ai_batch_limit = ai_batch_limit
        self._max_matches = max_matches
        self._matches: OrderedDict[str, _Match] = OrderedDict()
        self._lock = Lock()

    def create(self, players: int, human_seat: int, agent: Agent, seed: int) -> dict:
        game = Game(players, seed=seed)
        if type(human_seat) is not int or not 0 <= human_seat < players:
            raise ValueError("Choose a human seat in this match.")
        match = _Match(game, human_seat, agent, seed, Random(seed))
        self._play_ai(game, match, match.rng, match.events)
        match.events = match.events[-EVENT_LIMIT:]
        match_id = uuid4().hex
        result = match.snapshot(match_id)
        with self._lock:
            self._matches[match_id] = match
            if len(self._matches) > self._max_matches:
                self._matches.popitem(last=False)
        return result

    def get(self, match_id: str) -> dict:
        match = self._get(match_id)
        with match.lock:
            return match.snapshot(match_id)

    def move(self, match_id: str, revision: int, action_id: int) -> dict:
        if type(action_id) is not int:
            raise ValueError("Choose a legal action ID.")
        return self._transition(match_id, revision, action_id)

    def advance(self, match_id: str, revision: int) -> dict:
        return self._transition(match_id, revision, None)

    def _get(self, match_id: str) -> _Match:
        with self._lock:
            match = self._matches.get(match_id) if isinstance(match_id, str) else None
            if match is None:
                raise MatchNotFound("This match has expired. Start a new game.")
            self._matches.move_to_end(match_id)
            return match

    def _transition(self, match_id: str, revision: int, action_id: int | None) -> dict:
        match = self._get(match_id)
        with match.lock:
            if type(revision) is not int or revision != match.revision:
                raise StaleMatch("The position has changed. Refresh it before making another move.")
            if match.game.done:
                raise ValueError("This match is finished.")
            human_turn = match.game.player == match.human_seat
            if (action_id is not None) != human_turn:
                raise ValueError("Choose one of your legal moves." if human_turn else "It is an AI player's turn.")

            # Work on a copy so a failed bot decision cannot consume a human move or a dice roll.
            game = Game.from_dict(match.game.to_dict())
            rng = Random()
            rng.setstate(match.rng.getstate())
            events = match.events.copy()
            if action_id is not None:
                _record(game.step(action_id), events)
            self._play_ai(game, match, rng, events)

            match.game = game
            match.rng = rng
            match.events = events[-EVENT_LIMIT:]
            match.revision += 1
            return match.snapshot(match_id)

    def _play_ai(self, game: Game, match: _Match, rng: Random, events: list[dict]) -> None:
        for _ in range(self._ai_batch_limit):
            if game.done or game.player == match.human_seat:
                return
            action = match.agent.choose_actions([game], rng)[0]
            _record(game.step(action), events)


def _describe_action(game: Game, action_id: int) -> dict:
    action = ACTIONS[action_id]
    source, target, amount = action.source, action.target, action.amount
    match action.kind:
        case "deploy":
            amount = move_amount(amount, 1, game.remaining)
        case "defend":
            source, target = game.pending_source, game.pending_target
        case "occupy":
            source, target = game.pending_source, game.pending_target
            amount = move_amount(amount, game.minimum_move, game.troops[source] - 1)
        case "fortify_move":
            source = game.pending_source
            amount = move_amount(amount, 1, game.troops[source] - 1)
    return {
        "id": action_id,
        "kind": action.kind,
        "source": source,
        "target": target,
        "amount": amount,
        "label": _action_label(action.kind, game.phase, source, target, amount),
    }


def _territory_name(index: int) -> str:
    return TERRITORIES[index].name if index >= 0 else ""


def _quantity(amount: int, singular: str, plural: str) -> str:
    return f"{amount} {singular if amount == 1 else plural}"


def _action_label(kind: str, phase: str, source: int, target: int, amount: int) -> str:
    origin, destination = _territory_name(source), _territory_name(target)
    match kind:
        case "claim":
            return f"Claim {destination}"
        case "deploy":
            return f"Deploy {_quantity(amount, 'troop', 'troops')} to {destination}"
        case "attack":
            return f"Attack {destination} from {origin} with {_quantity(amount, 'die', 'dice')}"
        case "defend":
            return f"Defend {destination} with {_quantity(amount, 'die', 'dice')}"
        case "occupy":
            return f"Move {_quantity(amount, 'troop', 'troops')} into {destination}"
        case "trade":
            return "Trade one of each card" if amount == 3 else f"Trade three {CARD_SYMBOLS[amount]} cards"
        case "fortify":
            return f"Fortify from {origin}"
        case "fortify_move":
            return f"Transfer {_quantity(amount, 'troop', 'troops')} to {destination}"
        case _:
            return {"trade": "Skip trade", "attack": "End attacks"}.get(phase, "End turn")


def _record(event: dict, events: list[dict]) -> None:
    event["actor"] = event["player"]
    event["sequence"] = events[-1]["sequence"] + 1 if events else 1
    if event["kind"] == "defend":
        attack = ", ".join(map(str, event["attack_roll"]))
        defense = ", ".join(map(str, event["defense_roll"]))
        attacker = _quantity(event["attack_losses"], "troop", "troops")
        defender = _quantity(event["defense_losses"], "troop", "troops")
        event["label"] = (
            f"Dice at {_territory_name(event['target'])} · {attack} against {defense} "
            f"· Attacker lost {attacker}, defender lost {defender}"
        )
    else:
        label = _action_label(event["kind"], event["phase"], event["source"], event["target"], event["amount"])
        if event["kind"] == "trade":
            label += f" for {_quantity(event['bonus'], 'troop', 'troops')}"
        if "card" in event:
            label += f" · Earned a {CARD_SYMBOLS[event['card']]} card"
        event["label"] = label
    events.append(event)


def _copy_event(event: dict) -> dict:
    return {key: value.copy() if isinstance(value, list) else value for key, value in event.items()}
