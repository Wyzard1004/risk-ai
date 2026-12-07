"""Seedable rules and stable action IDs for the Atlas Arena board."""

from dataclasses import asdict, dataclass
from operator import index
from random import Random

from .board import ADJACENCY, BOARD_ID, REGIONS, REGION_TERRITORIES, TERRITORIES

TERRITORY_COUNT = len(TERRITORIES)
MAX_PLAYERS = 5
CARD_TYPES = 3
HAND_LIMIT = 5
PHASES = (
    "claim", "setup", "trade", "reinforce", "attack", "defend", "occupy",
    "fortify", "fortify_move", "finished",
)


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    source: int = -1
    target: int = -1
    amount: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


ACTIONS = (
    Action("pass"),
    *(Action("claim", target=tile) for tile in range(TERRITORY_COUNT)),
    *(Action("deploy", target=tile, amount=mode) for tile in range(TERRITORY_COUNT) for mode in (1, 2, 3)),
    *(Action("attack", source, target, dice) for source, neighbors in enumerate(ADJACENCY)
      for target in neighbors for dice in (1, 2, 3)),
    *(Action("defend", amount=dice) for dice in (1, 2)),
    *(Action("occupy", amount=mode) for mode in (1, 2, 3)),
    *(Action("trade", amount=kind) for kind in range(4)),
    *(Action("fortify", source=tile) for tile in range(TERRITORY_COUNT)),
    *(Action("fortify_move", target=tile, amount=mode) for tile in range(TERRITORY_COUNT) for mode in (1, 2, 3)),
)
ACTION_COUNT = len(ACTIONS)
ACTION_IDS = {action: index for index, action in enumerate(ACTIONS)}
PASS = ACTION_IDS[Action("pass")]
CLAIM = tuple(ACTION_IDS[Action("claim", target=tile)] for tile in range(TERRITORY_COUNT))
DEPLOY = tuple(ACTION_IDS[Action("deploy", target=tile, amount=1)] for tile in range(TERRITORY_COUNT))
ATTACK = tuple(
    tuple((target, ACTION_IDS[Action("attack", source, target, 1)]) for target in neighbors)
    for source, neighbors in enumerate(ADJACENCY)
)
DEFEND = ACTION_IDS[Action("defend", amount=1)]
OCCUPY = ACTION_IDS[Action("occupy", amount=1)]
TRADE = ACTION_IDS[Action("trade", amount=0)]
FORTIFY = tuple(ACTION_IDS[Action("fortify", source=tile)] for tile in range(TERRITORY_COUNT))
FORTIFY_MOVE = tuple(ACTION_IDS[Action("fortify_move", target=tile, amount=1)] for tile in range(TERRITORY_COUNT))

STATE_FIELDS = (
    "players", "owners", "troops", "hands", "player", "turn_player", "phase", "remaining",
    "turn", "max_turns", "winner", "outcome", "captured", "pending_source", "pending_target",
    "pending_dice", "minimum_move", "setup_reserves", "trade_count",
)


def move_amount(mode: int, minimum: int, maximum: int) -> int:
    return (minimum, (minimum + maximum) // 2, maximum)[mode - 1]


def _quantity_offsets(minimum: int, maximum: int) -> tuple[int, ...]:
    span = maximum - minimum
    if span == 0:
        return (0,)
    if span == 1:
        return (0, 2)
    return (0, 1, 2)


class Game:
    __slots__ = (*STATE_FIELDS, "_rng")

    def __init__(self, players: int = 3, seed: int | None = None, max_turns: int = 200):
        if type(players) is not int or not 3 <= players <= MAX_PLAYERS:
            raise ValueError("players must be between 3 and 5")
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        self.players = players
        self.owners = [-1] * TERRITORY_COUNT
        self.troops = [0] * TERRITORY_COUNT
        self.hands = [[0] * CARD_TYPES for _ in range(players)]
        self.player = 0
        self.turn_player = 0
        self.phase = "claim"
        self.remaining = 0
        self.turn = 0
        self.max_turns = max_turns
        self.winner = None
        self.outcome = None
        self.captured = False
        self.pending_source = -1
        self.pending_target = -1
        self.pending_dice = 0
        self.minimum_move = 0
        self.setup_reserves = [0] * players
        self.trade_count = 0
        self._rng = Random(seed)

    @property
    def done(self) -> bool:
        return self.phase == "finished"

    def _trade_actions(self) -> list[int]:
        hand = self.hands[self.turn_player]
        result = [TRADE + index for index, count in enumerate(hand) if count >= 3]
        if all(hand):
            result.append(TRADE + 3)
        return result

    def _connected_destinations(self, source: int) -> list[int]:
        frontier = [source]
        seen = {source}
        targets = []
        for tile in frontier:
            for neighbor in ADJACENCY[tile]:
                if self.owners[neighbor] == self.turn_player and neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append(neighbor)
                    targets.append(neighbor)
        return targets

    def legal_actions(self) -> list[int]:
        phase = self.phase
        if phase == "claim":
            return [action for action, owner in zip(CLAIM, self.owners) if owner == -1]
        if phase in ("setup", "reinforce"):
            offsets = _quantity_offsets(1, self.remaining)
            return [base + offset for base, owner in zip(DEPLOY, self.owners) if owner == self.player
                    for offset in offsets]
        if phase == "trade":
            result = self._trade_actions()
            if sum(self.hands[self.player]) < HAND_LIMIT:
                result.append(PASS)
            return result
        if phase == "attack":
            result = [PASS]
            for source, owner in enumerate(self.owners):
                if owner != self.player or self.troops[source] < 2:
                    continue
                dice = min(3, self.troops[source] - 1)
                for target, base in ATTACK[source]:
                    if self.owners[target] != self.player:
                        result.extend(range(base, base + dice))
            return result
        if phase == "defend":
            return list(range(DEFEND, DEFEND + min(2, self.troops[self.pending_target])))
        if phase == "occupy":
            return [OCCUPY + offset for offset in _quantity_offsets(
                self.minimum_move, self.troops[self.pending_source] - 1,
            )]
        if phase == "fortify":
            return [PASS, *(FORTIFY[source] for source, owner in enumerate(self.owners)
                            if owner == self.player and self.troops[source] > 1
                            and any(self.owners[target] == owner for target in ADJACENCY[source]))]
        if phase == "fortify_move":
            offsets = _quantity_offsets(1, self.troops[self.pending_source] - 1)
            return [PASS, *(FORTIFY_MOVE[target] + offset for target in self._connected_destinations(self.pending_source)
                            for offset in offsets)]
        return []

    def legal_mask(self) -> list[bool]:
        mask = [False] * ACTION_COUNT
        for action in self.legal_actions():
            mask[action] = True
        return mask

    def _clear_pending(self) -> None:
        self.pending_source = -1
        self.pending_target = -1
        self.pending_dice = 0
        self.minimum_move = 0

    def _start_turn(self, player: int) -> None:
        self.turn += 1
        self.player = self.turn_player = player
        self.captured = False
        owned = self.owners.count(player)
        self.remaining = max(3, owned // 4) + sum(
            region.bonus for region, tiles in zip(REGIONS, REGION_TERRITORIES)
            if all(self.owners[tile] == player for tile in tiles)
        )
        self.phase = "trade" if self._trade_actions() else "reinforce"

    def _finish_turn(self, event: dict) -> None:
        self._clear_pending()
        if self.captured:
            card = self._rng.randrange(CARD_TYPES)
            self.hands[self.turn_player][card] += 1
            event["card"] = card
        if self.turn >= self.max_turns:
            scores = [(self.owners.count(seat), sum(troops for owner, troops in zip(self.owners, self.troops)
                                                    if owner == seat)) for seat in range(self.players)]
            best = max(scores)
            self.winner = scores.index(best) if scores.count(best) == 1 else None
            self.outcome = "turn_limit"
            self.phase = "finished"
            return
        for offset in range(1, self.players + 1):
            next_player = (self.turn_player + offset) % self.players
            if next_player in self.owners:
                self._start_turn(next_player)
                return

    def _claim(self, target: int) -> None:
        self.owners[target] = self.player
        self.troops[target] = 1
        self.player = self.turn_player = (self.player + 1) % self.players
        if -1 not in self.owners:
            troop_budget = 4 + (TERRITORY_COUNT + self.players - 1) // self.players
            self.setup_reserves = [troop_budget - self.owners.count(seat) for seat in range(self.players)]
            self.player = self.turn_player = 0
            self.remaining = self.setup_reserves[0]
            self.phase = "setup"

    def _deploy(self, action: Action, event: dict) -> None:
        count = move_amount(action.amount, 1, self.remaining)
        self.troops[action.target] += count
        self.remaining -= count
        event["amount"] = count
        if self.phase == "setup":
            self.setup_reserves[self.player] = self.remaining
            if self.remaining:
                return
            next_player = self.player + 1
            if next_player < self.players:
                self.player = self.turn_player = next_player
                self.remaining = self.setup_reserves[next_player]
            else:
                self._start_turn(0)
        elif self.remaining == 0:
            self.phase = "attack"

    def _defend(self, dice: int, event: dict) -> None:
        source = self.pending_source
        target = self.pending_target
        attack_roll = sorted((self._rng.randint(1, 6) for _ in range(self.pending_dice)), reverse=True)
        defense_roll = sorted((self._rng.randint(1, 6) for _ in range(dice)), reverse=True)
        attack_losses = sum(attack <= defense for attack, defense in zip(attack_roll, defense_roll))
        defense_losses = min(len(attack_roll), len(defense_roll)) - attack_losses
        self.troops[source] -= attack_losses
        self.troops[target] -= defense_losses
        event.update(source=source, target=target, attack_roll=attack_roll, defense_roll=defense_roll,
                     attack_losses=attack_losses, defense_losses=defense_losses)
        self.player = self.turn_player
        if self.troops[target] == 0:
            self.minimum_move = self.pending_dice
            self.phase = "occupy"
        else:
            self._clear_pending()
            self.phase = "attack"

    def _occupy(self, mode: int, event: dict) -> None:
        source = self.pending_source
        target = self.pending_target
        defeated = self.owners[target]
        count = move_amount(mode, self.minimum_move, self.troops[source] - 1)
        self.troops[source] -= count
        self.troops[target] = count
        self.owners[target] = self.player
        self.captured = True
        event.update(source=source, target=target, amount=count, captured=True)
        self._clear_pending()
        self.phase = "attack"
        if defeated not in self.owners:
            event["eliminated"] = defeated
            self.hands[self.player] = [a + b for a, b in zip(self.hands[self.player], self.hands[defeated])]
            self.hands[defeated] = [0] * CARD_TYPES
            if self.owners.count(self.player) == TERRITORY_COUNT:
                self.winner = self.player
                self.outcome = "conquest"
                self.phase = "finished"
            elif sum(self.hands[self.player]) >= HAND_LIMIT:
                self.phase = "trade"

    def _trade(self, kind: int, event: dict) -> None:
        hand = self.hands[self.player]
        if kind == CARD_TYPES:
            for i in range(CARD_TYPES):
                hand[i] -= 1
        else:
            hand[kind] -= 3
        bonus = min(9, 4 + self.trade_count)
        self.trade_count += 1
        self.remaining += bonus
        event["bonus"] = bonus
        if not self._trade_actions():
            self.phase = "reinforce"

    def _pass(self, event: dict) -> None:
        if self.phase == "trade":
            self.phase = "reinforce" if self.remaining else "attack"
        elif self.phase == "attack":
            self.phase = "fortify"
        else:
            self._finish_turn(event)

    def step(self, action_id: int) -> dict:
        try:
            action_id = -1 if isinstance(action_id, bool) else index(action_id)
        except TypeError as error:
            raise ValueError("action must be an integer ID") from error
        if action_id not in self.legal_actions():
            raise ValueError(f"action {action_id!r} is illegal in the {self.phase} phase")
        return self._step_legal(action_id)

    def _step_legal(self, action_id: int) -> dict:
        """Advance an action already selected from the current legal mask."""
        action = ACTIONS[action_id]
        event = {
            "action": action_id, "kind": action.kind, "player": self.player, "turn": self.turn,
            "phase": self.phase, "source": action.source, "target": action.target, "amount": action.amount,
        }
        match action.kind:
            case "claim":
                self._claim(action.target)
            case "deploy":
                self._deploy(action, event)
            case "attack":
                self.pending_source = action.source
                self.pending_target = action.target
                self.pending_dice = action.amount
                self.player = self.owners[action.target]
                self.phase = "defend"
            case "defend":
                self._defend(action.amount, event)
            case "occupy":
                self._occupy(action.amount, event)
            case "trade":
                self._trade(action.amount, event)
            case "fortify":
                self.pending_source = action.source
                self.phase = "fortify_move"
            case "fortify_move":
                source = self.pending_source
                count = move_amount(action.amount, 1, self.troops[source] - 1)
                self.troops[source] -= count
                self.troops[action.target] += count
                event.update(source=source, amount=count)
                self._finish_turn(event)
            case "pass":
                self._pass(event)
        event["next_phase"] = self.phase
        if self.done:
            event.update(outcome=self.outcome, winner=self.winner)
        return event

    def to_dict(self, include_rng: bool = True) -> dict:
        state = {key: getattr(self, key) for key in STATE_FIELDS}
        state.update(version=1, board=BOARD_ID, done=self.done, owners=self.owners.copy(), troops=self.troops.copy(),
                     hands=[hand.copy() for hand in self.hands], setup_reserves=self.setup_reserves.copy())
        if include_rng:
            version, numbers, gaussian = self._rng.getstate()
            state["rng_state"] = [version, list(numbers), gaussian]
        return state

    @classmethod
    def from_dict(cls, state: dict, seed: int | None = None) -> "Game":
        if not isinstance(state, dict) or state.get("version", 1) != 1:
            raise ValueError("state must be a version 1 JSON object")
        if not {"players", "owners", "troops", "phase"} <= state.keys():
            raise ValueError("state must include players, owners, troops and phase")
        if state.get("board", BOARD_ID) != BOARD_ID:
            raise ValueError(f"This position belongs to a different board. The active board is {BOARD_ID}.")
        if "board" not in state and isinstance(state["owners"], list):
            previous_board = {32: "32-territory Meridian board", 40: "40-territory Earth board"}.get(len(state["owners"]))
            if previous_board:
                raise ValueError(f"This position uses the previous {previous_board}. The active Earth board has {TERRITORY_COUNT} territories.")
        game = cls(state["players"], seed, state.get("max_turns", 200))
        for key in STATE_FIELDS:
            if key in state:
                setattr(game, key, state[key])
        if "turn_player" not in state:
            game.turn_player = game.player
        if "turn" not in state and game.phase not in ("claim", "setup"):
            game.turn = 1
        game._validate()
        game.owners = game.owners.copy()
        game.troops = game.troops.copy()
        game.hands = [hand.copy() for hand in game.hands]
        game.setup_reserves = game.setup_reserves.copy()
        if seed is None and "rng_state" in state:
            try:
                version, numbers, gaussian = state["rng_state"]
                game._rng.setstate((version, tuple(numbers), gaussian))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("invalid rng_state") from error
        return game

    def _validate(self) -> None:
        def check_vector(values: list, length: int, low: int, high: int | None = None) -> bool:
            return isinstance(values, list) and len(values) == length and all(
                type(value) is int and value >= low and (high is None or value <= high) for value in values
            )

        if self.phase not in PHASES:
            raise ValueError("invalid phase")
        if not check_vector([self.player, self.turn_player], 2, 0, self.players - 1):
            raise ValueError("invalid player or turn_player")
        if not check_vector(self.owners, TERRITORY_COUNT, -1, self.players - 1):
            raise ValueError(f"owners must have {TERRITORY_COUNT} territory owner IDs")
        if not check_vector(self.troops, TERRITORY_COUNT, 0):
            raise ValueError(f"troops must have {TERRITORY_COUNT} nonnegative troop counts")
        if not isinstance(self.hands, list) or len(self.hands) != self.players or not all(
            check_vector(hand, CARD_TYPES, 0) for hand in self.hands
        ):
            raise ValueError("hands must have three card counts for each player")
        if not check_vector(self.setup_reserves, self.players, 0):
            raise ValueError("setup_reserves must have a nonnegative count for each player")
        if not check_vector([self.turn], 1, 0, self.max_turns) or not check_vector(
            [self.remaining, self.trade_count, self.pending_dice, self.minimum_move], 4, 0
        ):
            raise ValueError("invalid turn, remaining, trade_count, pending_dice or minimum_move")
        if (self.turn == 0) != (self.phase in ("claim", "setup")):
            raise ValueError("turn must be zero during setup and positive after setup")
        if not check_vector([self.pending_source, self.pending_target], 2, -1, TERRITORY_COUNT - 1):
            raise ValueError("invalid pending territory")
        if type(self.captured) is not bool:
            raise ValueError("captured must be a boolean")
        if self.winner is not None and not check_vector([self.winner], 1, 0, self.players - 1):
            raise ValueError("invalid winner")
        if self.done:
            if self.outcome not in ("conquest", "turn_limit"):
                raise ValueError("a finished game needs an outcome")
            if self.outcome == "conquest" and (self.winner is None or self.owners.count(self.winner) != TERRITORY_COUNT):
                raise ValueError("conquest requires a winner that owns every territory")
        elif self.winner is not None or self.outcome is not None:
            raise ValueError("an active game cannot have a winner or outcome")
        zero_tile = self.pending_target if self.phase == "occupy" else -1
        for tile, (owner, troops) in enumerate(zip(self.owners, self.troops)):
            if owner == -1:
                if self.phase != "claim" or troops:
                    raise ValueError("only unclaimed territories can have owner -1")
            elif (troops == 0) != (tile == zero_tile):
                raise ValueError("an owned territory needs troops except during occupation")
        if self.phase == "claim":
            unclaimed = self.owners.count(-1)
            rounds, extra = divmod(TERRITORY_COUNT - unclaimed, self.players)
            if not unclaimed or self.player != extra or any(
                self.owners.count(seat) != rounds + (seat < extra) for seat in range(self.players)
            ):
                raise ValueError("claim state must follow the rotating order and have unclaimed territories")
        if self.phase != "claim" and self.turn_player not in self.owners:
            raise ValueError("turn_player needs an owned territory")
        if self.phase not in ("claim", "finished") and len(set(self.owners)) < 2:
            raise ValueError("an active game needs at least two surviving seats")
        if self.phase != "defend" and self.player != self.turn_player:
            raise ValueError("player and turn_player may only differ during defense")
        if self.phase in ("setup", "reinforce") and self.remaining == 0:
            raise ValueError("deployment needs at least one available troop")
        if self.phase == "setup" and (
            self.remaining != self.setup_reserves[self.player]
            or any(self.setup_reserves[:self.player])
            or not all(self.setup_reserves[self.player:])
            or len(set(self.owners)) != self.players
        ):
            raise ValueError("setup needs territories for every player and reserves for each remaining deployment")
        if self.phase in ("defend", "occupy", "fortify_move"):
            source = self.pending_source
            if source == -1 or self.owners[source] != self.turn_player or self.troops[source] < 2:
                raise ValueError("pending_source needs movable troops owned by turn_player")
            if self.phase == "fortify_move":
                return
            target = self.pending_target
            if target not in ADJACENCY[source] or self.owners[target] == self.turn_player:
                raise ValueError("pending_target must be an adjacent enemy territory")
            if not 1 <= self.pending_dice <= min(3, self.troops[source] - 1):
                raise ValueError("pending_dice exceeds the available attack dice")
            if self.phase == "defend" and self.player != self.owners[target]:
                raise ValueError("player must own the pending defense territory")
            if self.phase == "occupy" and self.minimum_move != self.pending_dice:
                raise ValueError("minimum_move must equal the committed attack dice")
