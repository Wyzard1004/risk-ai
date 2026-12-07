"""Masked actor-critic, feature encoding, and portable model checkpoints."""

from collections.abc import Sequence
from hashlib import sha256
from math import log1p
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np
import torch
from torch import nn

from .board import BOARD_ID, TERRITORIES
from .game import ACTION_COUNT, ACTIONS, PHASES, Game
from .heuristic import action_scores

FEATURE_VERSION = 1
CHECKPOINT_VERSION = 2
ACTION_SIGNATURE = sha256(repr([(item.kind, item.source, item.target, item.amount) for item in ACTIONS]).encode()).hexdigest()
TERRITORY_COUNT = len(TERRITORIES)
TERRITORY_FEATURES = 9
GLOBAL_FEATURES = len(PHASES) + 3 + 5 + 5 + 3 + 7
INPUT_SIZE = TERRITORY_COUNT * TERRITORY_FEATURES + GLOBAL_FEATURES
TERRITORY_ROWS = np.arange(TERRITORY_COUNT)
PHASE_INDEX = {phase: index for index, phase in enumerate(PHASES)}


class ActorCritic(nn.Module):
    def __init__(self, width: int = 256) -> None:
        super().__init__()
        self.width = width
        self.hidden = nn.Sequential(
            nn.Linear(INPUT_SIZE, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.actor = nn.Linear(width, ACTION_COUNT)
        self.critic = nn.Linear(width, 1)
        nn.init.normal_(self.actor.weight, std=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.hidden(observations)
        return self.actor(embedding), self.critic(embedding).squeeze(-1)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except (RuntimeError, TypeError) as error:
        raise ValueError("Device must be auto, cpu, cuda, or cuda:<index>") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable to this PyTorch installation")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Device must be auto, cpu, cuda, or cuda:<index>")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {device.index} is unavailable")
    return device


def masked_logits(logits: torch.Tensor, mask: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    return (logits.float() + prior).masked_fill(~mask, -1.0e9)


class BatchInputs:
    """Reusable host feature and mask buffers, pinned for transfer on CUDA."""

    def __init__(self, size: int, device: torch.device) -> None:
        self.device = device
        pinned = device.type == "cuda"
        self.observations = torch.empty((size, INPUT_SIZE), dtype=torch.float32, pin_memory=pinned)
        self.legal = torch.empty((size, ACTION_COUNT), dtype=torch.bool, pin_memory=pinned)
        self.prior = torch.empty((size, ACTION_COUNT), dtype=torch.float32, pin_memory=pinned)
        self.observations_np = self.observations.numpy()
        self.legal_np = self.legal.numpy()
        self.prior_np = self.prior.numpy()
        self.owners = np.empty((size, TERRITORY_COUNT), dtype=np.int8)
        self.actors = np.empty((size, 1), dtype=np.int8)
        self.player_counts = np.empty((size, 1), dtype=np.int8)
        self.batch_rows = np.arange(size)[:, None]

    def encode(
        self,
        games: Sequence[Game],
        heuristic_weight: float,
        legal_actions: Sequence[list[int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = len(games)
        observations = self.observations_np[:size]
        observations.fill(0)
        self.legal_np[:size].fill(False)
        self.prior_np[:size].fill(0)
        split = TERRITORY_COUNT * TERRITORY_FEATURES
        nodes = observations[:, :split].reshape(size, TERRITORY_COUNT, TERRITORY_FEATURES)
        for row, game in enumerate(games):
            self.owners[row] = game.owners
            self.actors[row, 0] = game.player
            self.player_counts[row, 0] = game.players
            nodes[row, :, 6] = game.troops
            if game.pending_source >= 0:
                nodes[row, game.pending_source, 7] = 1
            if game.pending_target >= 0:
                nodes[row, game.pending_target, 8] = 1
            _write_context(game, observations[row, split:])
            legal = game.legal_actions() if legal_actions is None else legal_actions[row]
            self.legal_np[row, legal] = True
            if heuristic_weight:
                self.prior_np[row, legal] = np.multiply(action_scores(game, legal), heuristic_weight)
        owners = self.owners[:size]
        relative_owners = (owners - self.actors[:size]) % self.player_counts[:size] + 1
        relative_owners[owners < 0] = 0
        nodes[self.batch_rows[:size], TERRITORY_ROWS, relative_owners] = 1
        troops = nodes[:, :, 6]
        np.log1p(troops, out=troops)
        troops *= 0.2
        return (
            self.observations[:size].to(self.device, non_blocking=True),
            self.legal[:size].to(self.device, non_blocking=True),
            self.prior[:size].to(self.device, non_blocking=True),
        )


def _write_context(game: Game, context: np.ndarray) -> None:
    offset = len(PHASES)
    context[PHASE_INDEX[game.phase]] = 1
    context[offset + game.players - 3] = 1
    offset += 3
    context[offset + (game.turn_player - game.player) % game.players] = 1
    offset += 5
    for relative_seat in range(game.players):
        hand = game.hands[(game.player + relative_seat) % game.players]
        context[offset + relative_seat] = sum(hand) * 0.1
    offset += 5
    context[offset : offset + 3] = [cards * 0.2 for cards in game.hands[game.player]]
    offset += 3
    context[offset:] = (
        log1p(game.remaining) * 0.2,
        game.turn / game.max_turns,
        float(game.captured),
        game.pending_dice / 3,
        log1p(game.minimum_move) * 0.2,
        log1p(game.setup_reserves[game.player]) * 0.2,
        min(game.trade_count, 5) * 0.2,
    )


class ModelAgent:
    def __init__(
        self,
        name: str,
        model: ActorCritic,
        device: torch.device,
        *,
        heuristic_weight: float = 0.0,
        greedy: bool = False,
    ) -> None:
        self.name = name
        self.model = model.eval()
        self.device = device
        self.heuristic_weight = heuristic_weight
        self.greedy = greedy
        self.inputs: BatchInputs | None = None
        self._lock = Lock()

    @torch.inference_mode()
    def choose_actions(self, games: Sequence[Game], rng: Random) -> list[int]:
        legal = [game.legal_actions() for game in games]
        decisions = [actions[0] for actions in legal]
        branching = [index for index, actions in enumerate(legal) if len(actions) > 1]
        if not branching:
            return decisions
        with self._lock:
            if self.inputs is None or len(self.inputs.observations) < len(branching):
                self.inputs = BatchInputs(max(16, len(branching)), self.device)
            observations, mask, prior = self.inputs.encode(
                [games[index] for index in branching], self.heuristic_weight, [legal[index] for index in branching],
            )
            logits = masked_logits(self.model(observations)[0], mask, prior)
            if self.greedy:
                chosen = logits.argmax(dim=-1)
            else:
                generator = torch.Generator(device=self.device).manual_seed(rng.getrandbits(64))
                chosen = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator).squeeze(-1)
            selected = chosen.tolist()
        for index, action in zip(branching, selected):
            decisions[index] = action
        return decisions


def checkpoint_metadata(model: ActorCritic, heuristic_weight: float) -> dict:
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "feature_version": FEATURE_VERSION,
        "board": BOARD_ID,
        "action_signature": ACTION_SIGNATURE,
        "width": model.width,
        "heuristic_weight": heuristic_weight,
        "model": model.state_dict(),
    }


def read_checkpoint(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict) and data.get("board") != BOARD_ID:
        raise ValueError(f"{path.name} was trained for a different board. Choose a checkpoint for {BOARD_ID}.")
    if (
        not isinstance(data, dict)
        or data.get("checkpoint_version") != CHECKPOINT_VERSION
        or data.get("feature_version") != FEATURE_VERSION
        or data.get("action_signature") != ACTION_SIGNATURE
    ):
        raise ValueError(f"Checkpoint is incompatible with this version: {path.name}")
    return data


def model_from_checkpoint(checkpoint: dict, device: torch.device) -> ActorCritic:
    model = ActorCritic(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def load_model_agent(path: Path, device: str, *, greedy: bool = False) -> ModelAgent:
    target = choose_device(device)
    checkpoint = read_checkpoint(path)
    return ModelAgent(path.stem, model_from_checkpoint(checkpoint, target), target,
                      heuristic_weight=checkpoint["heuristic_weight"], greedy=greedy)


def write_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
