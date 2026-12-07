"""Batched, masked PPO with a rotating league of frozen self-play opponents."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import errno
import json
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import DEFAULT_RUN_DIRECTORY
from .arena import Agent, dispatch, load_agent
from .game import ACTION_COUNT, TERRITORY_COUNT, Game
from .model import (
    INPUT_SIZE, ActorCritic, BatchInputs, ModelAgent, checkpoint_metadata, choose_device,
    masked_logits, model_from_checkpoint, read_checkpoint, write_checkpoint,
)
from .rewards import RewardWeights, position_value, terminal_reward


@dataclass(frozen=True, slots=True)
class TrainConfig:
    run_dir: Path = Path(DEFAULT_RUN_DIRECTORY)
    updates: int = 100
    envs: int = 96
    rollout_steps: int = 48
    batch_size: int = 1024
    epochs: int = 4
    width: int = 256
    players: tuple[int, ...] = (3, 4, 5)
    seed: int = 0
    device: str = "auto"
    opponent_device: str = "cpu"
    precision: str = "auto"
    cpu_threads: int = 1
    max_turns: int = 200
    max_actions: int = 20_000
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    heuristic_weight: float = 0.8
    final_heuristic_weight: float = 0.0
    heuristic_decay_updates: int = 100
    checkpoint_every: int = 10
    snapshot_every: int = 5
    league_size: int = 4
    opponents: tuple[str, ...] = ()
    resume: Path | None = None

    def validate(self) -> None:
        for name in (
            "updates", "envs", "rollout_steps", "batch_size", "epochs", "width", "cpu_threads", "max_turns",
            "heuristic_decay_updates", "checkpoint_every", "snapshot_every", "league_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name.replace('_', '-')} must be positive")
        if self.max_actions < TERRITORY_COUNT:
            raise ValueError(f"max-actions must be at least {TERRITORY_COUNT}")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if not self.players or any(not 3 <= count <= 5 for count in self.players):
            raise ValueError("players must contain values from 3 to 5")
        if self.precision not in ("auto", "fp32", "bf16"):
            raise ValueError("precision must be auto, fp32, or bf16")
        for name in ("gamma", "gae_lambda", "clip_range"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name.replace('_', '-')} must be between 0 (exclusive) and 1")
        for name in ("learning_rate", "entropy_coef", "value_coef", "heuristic_weight", "final_heuristic_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name.replace('_', '-')} must be finite and nonnegative")
        if self.learning_rate == 0:
            raise ValueError("learning-rate must be positive")
        if self.final_heuristic_weight > self.heuristic_weight:
            raise ValueError("final-heuristic-weight cannot exceed heuristic-weight")


@dataclass(slots=True)
class _Match:
    game: Game
    opponents: list[Agent]
    learner: int
    actions: int = 0
    potential: float = 0.0
    episode_return: float = 0.0

    @property
    def eliminated(self) -> bool:
        return self.game.phase not in ("claim", "setup") and self.learner not in self.game.owners

    def ended(self, max_actions: int) -> bool:
        return self.game.done or self.actions >= max_actions or self.eliminated

    def opponent(self) -> Agent:
        player = self.game.player
        return self.opponents[player - int(player > self.learner)]

    def advance(self, action: int) -> None:
        self.game._step_legal(action)
        self.actions += 1


class _Rollout:
    def __init__(self, config: TrainConfig, device: torch.device) -> None:
        shape = config.rollout_steps, config.envs
        self.observations = torch.empty((*shape, INPUT_SIZE), device=device)
        self.mask = torch.empty((*shape, ACTION_COUNT), dtype=torch.bool, device=device)
        self.prior = torch.empty((*shape, ACTION_COUNT), device=device)
        self.actions = torch.empty(shape, dtype=torch.long, device=device)
        self.log_probs = torch.empty(shape, device=device)
        self.values = torch.empty(shape, device=device)
        self.rewards = np.empty(shape, dtype=np.float32)
        self.terminal = np.empty(shape, dtype=np.bool_)

    def targets(self, bootstrap: np.ndarray, config: TrainConfig) -> tuple[torch.Tensor, torch.Tensor]:
        values = self.values.cpu().numpy()
        advantages = np.empty_like(self.rewards)
        carry = np.zeros_like(bootstrap)
        next_value = bootstrap
        for step in range(len(values) - 1, -1, -1):
            continues = ~self.terminal[step]
            delta = self.rewards[step] + config.gamma * next_value * continues - values[step]
            carry = delta + config.gamma * config.gae_lambda * continues * carry
            advantages[step] = carry
            next_value = values[step]
        device = self.observations.device
        returns = torch.from_numpy((values + advantages).flatten()).to(device)
        advantage = torch.from_numpy(advantages.flatten()).to(device)
        return (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6), returns


class _Trainer:
    def __init__(self, config: TrainConfig, weights: RewardWeights, checkpoint: dict | None) -> None:
        self.config = config
        self.weights = weights
        self.device = choose_device(config.device)
        self.opponent_device = self.device if config.opponent_device == "same" else choose_device(config.opponent_device)
        self.cuda = self.device.type == "cuda"
        self.bf16 = False
        if self.cuda and config.precision != "fp32":
            with torch.cuda.device(self.device):
                self.bf16 = torch.cuda.is_bf16_supported()
        if config.precision == "bf16" and not self.bf16:
            raise ValueError("bf16 precision requires a CUDA GPU with bfloat16 support")
        torch.set_num_threads(config.cpu_threads)
        if self.cuda:
            torch.set_float32_matmul_precision("high")

        self.first_update = checkpoint["update"] + 1 if checkpoint else 1
        seed = (config.seed + (self.first_update - 1) * 1_000_003) % 2**64
        self.rng = Random(seed)
        torch.manual_seed(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.model = (
            model_from_checkpoint(checkpoint, self.device)
            if checkpoint else ActorCritic(config.width).to(self.device)
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate, fused=self.cuda)
        progress = checkpoint.get("progress", {}) if checkpoint else {}
        if checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            for group in self.optimizer.param_groups:
                group.update(lr=config.learning_rate, fused=self.cuda)

        self.actions = progress.get("actions", 0)
        self.environment_actions = progress.get("environment_actions", 0)
        self.episodes = progress.get("episodes", 0)
        self.wins = progress.get("wins", 0)
        self.truncated = progress.get("truncated", 0)
        self.eliminations = progress.get("eliminations", 0)
        self.turn_limit_games = progress.get("turn_limit_games", 0)
        self.elapsed_seconds = progress.get("elapsed_seconds", 0.0)
        self.recent_returns = deque(progress.get("recent_returns", []), maxlen=100)
        self.recent_wins = deque(progress.get("recent_wins", []), maxlen=100)
        loaded = {spec: load_agent(spec, str(self.opponent_device)) for spec in dict.fromkeys(config.opponents)}
        self.opponents = [loaded[spec] for spec in config.opponents]
        self.league: deque[Agent] = deque(maxlen=config.league_size)
        self._snapshot(self.first_update - 1)
        self.matches = [self._new_match() for _ in range(config.envs)]
        self.inputs = BatchInputs(config.envs, self.device)
        self.rollout = _Rollout(config, self.device)

    def weight(self, update: int) -> float:
        fraction = min(1.0, max(0.0, (update - 1) / self.config.heuristic_decay_updates))
        return self.config.heuristic_weight + fraction * (self.config.final_heuristic_weight - self.config.heuristic_weight)

    def _snapshot(self, update: int) -> None:
        model = deepcopy(self.model).requires_grad_(False).to(self.opponent_device)
        self.league.append(ModelAgent(
            f"snapshot-{update:06}", model, self.opponent_device, heuristic_weight=self.weight(update),
        ))

    def _new_match(self) -> _Match:
        players = self.rng.choice(self.config.players)
        game = Game(players, seed=self.rng.getrandbits(64), max_turns=self.config.max_turns)
        learner = self.rng.randrange(players)
        seats = self.rng.sample(self.opponents, min(len(self.opponents), players - 1))
        seats.extend(self.rng.choices(list(self.league), k=players - 1 - len(seats)))
        self.rng.shuffle(seats)
        return _Match(game, seats, learner)

    def _advance_opponents(self) -> None:
        limit = self.config.max_actions
        waiting = [match for match in self.matches if match.game.player != match.learner and not match.ended(limit)]
        while waiting:
            choices = dispatch([match.game for match in waiting], [match.opponent() for match in waiting], self.rng)
            for match, action in zip(waiting, choices):
                match.advance(action)
            self.environment_actions += len(waiting)
            waiting = [match for match in waiting if match.game.player != match.learner and not match.ended(limit)]

    @torch.no_grad()
    def collect(self, weight: float) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        n_envs = self.config.envs
        limit = self.config.max_actions
        batch = self.rollout
        for step in range(self.config.rollout_steps):
            new_matches = []
            for index, match in enumerate(self.matches):
                if match.actions == 0 or match.ended(limit):
                    if match.actions:
                        match = self.matches[index] = self._new_match()
                    new_matches.append(match)
            if new_matches:
                self._advance_opponents()
                for match in new_matches:
                    match.potential = position_value(match.game, match.learner, self.weights)

            observations, mask, prior = self.inputs.encode([match.game for match in self.matches], weight)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                logits, values = self.model(observations)
            log_probs = masked_logits(logits, mask, prior).log_softmax(dim=-1)
            choices = torch.multinomial(log_probs.exp(), 1, generator=self.generator)
            batch.observations[step].copy_(observations)
            batch.mask[step].copy_(mask)
            batch.prior[step].copy_(prior)
            batch.actions[step].copy_(choices.squeeze(-1))
            batch.log_probs[step].copy_(log_probs.gather(-1, choices).squeeze(-1))
            batch.values[step].copy_(values)

            for match, action in zip(self.matches, choices.squeeze(-1).tolist()):
                match.advance(action)
            self.actions += n_envs
            self.environment_actions += n_envs
            self._advance_opponents()
            for index, match in enumerate(self.matches):
                after = position_value(match.game, match.learner, self.weights)
                reward = after - match.potential
                match.potential = after
                finished = match.ended(limit)
                if finished:
                    reward += terminal_reward(match.game, match.learner, match.eliminated, self.weights)
                match.episode_return += reward
                batch.rewards[step, index] = reward
                batch.terminal[step, index] = finished
                if finished:
                    self._record_episode(match)

        bootstrap = np.zeros(n_envs, dtype=np.float32)
        live = [index for index, terminal in enumerate(batch.terminal[-1]) if not terminal]
        if live:
            observations, _, _ = self.inputs.encode([self.matches[index].game for index in live], 0.0)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                values = self.model(observations)[1]
            bootstrap[live] = values.float().cpu().numpy()
        return batch.targets(bootstrap, self.config)

    def _record_episode(self, match: _Match) -> None:
        won = match.game.winner == match.learner
        self.episodes += 1
        self.wins += won
        self.eliminations += match.eliminated
        self.truncated += not match.game.done and not match.eliminated
        self.turn_limit_games += match.game.outcome == "turn_limit"
        self.recent_returns.append(match.episode_return)
        self.recent_wins.append(won)

    def update(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict:
        self.model.train()
        config = self.config
        batch = self.rollout
        observations = batch.observations.flatten(0, 1)
        mask = batch.mask.flatten(0, 1)
        prior = batch.prior.flatten(0, 1)
        actions = batch.actions.flatten()
        old_log_probs = batch.log_probs.flatten()
        size = len(actions)
        statistics = torch.zeros(5, device=self.device)
        for _ in range(config.epochs):
            order = torch.randperm(size, device=self.device, generator=self.generator)
            for indices in order.split(config.batch_size):
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                    logits, predictions = self.model(observations[indices])
                all_log_probs = masked_logits(logits, mask[indices], prior[indices]).log_softmax(dim=-1)
                log_probs = all_log_probs.gather(1, actions[indices, None]).squeeze(1)
                log_ratio = log_probs - old_log_probs[indices]
                ratio = log_ratio.exp()
                advantage = advantages[indices]
                unclipped = ratio * advantage
                clipped = ratio.clamp(1 - config.clip_range, 1 + config.clip_range) * advantage
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                critic_loss = F.mse_loss(predictions.float(), returns[indices])
                entropy = -(all_log_probs.exp() * all_log_probs).sum(-1).mean()
                loss = actor_loss + config.value_coef * critic_loss - config.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = ((ratio - 1).abs() > config.clip_range).float().mean()
                    statistics.add_(torch.stack((actor_loss, critic_loss, entropy, approx_kl, clip_fraction)) * len(indices))
        values = (statistics / (config.epochs * size)).tolist()
        return dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"), values))

    def checkpoint(self, path: Path, update: int, weight: float, metrics: dict) -> None:
        payload = checkpoint_metadata(self.model, weight)
        progress = {
            key: metrics[key] for key in (
                "actions", "environment_actions", "episodes", "wins", "truncated", "eliminations",
                "turn_limit_games", "elapsed_seconds",
            )
        }
        progress.update(recent_returns=list(self.recent_returns), recent_wins=list(self.recent_wins))
        payload.update(update=update, progress=progress, optimizer=self.optimizer.state_dict(), rewards=asdict(self.weights))
        write_checkpoint(path, payload)


def train(config: TrainConfig, weights: RewardWeights | None = None) -> Path:
    config.validate()
    config.run_dir.mkdir(parents=True, exist_ok=True)
    with (config.run_dir / ".training.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise ValueError(f"Training directory is already locked: {config.run_dir}") from error
        return _train(config, weights)


def _train(config: TrainConfig, weights: RewardWeights | None) -> Path:
    metrics_path = config.run_dir / "metrics.jsonl"
    checkpoint = read_checkpoint(config.resume) if config.resume else None
    if weights is None and checkpoint:
        weights = RewardWeights(**checkpoint.get("rewards", {}))
    _prepare_metrics(metrics_path, checkpoint)

    trainer = _Trainer(config, weights or RewardWeights(), checkpoint)
    started = perf_counter()
    final_update = trainer.first_update + config.updates - 1
    checkpoint_path = config.run_dir / "checkpoints" / f"update-{final_update:06}.pt"
    with metrics_path.open("a", encoding="utf-8", buffering=1) as stream:
        for update in range(trainer.first_update, final_update + 1):
            update_started = perf_counter()
            actions_before = trainer.environment_actions
            weight = trainer.weight(update)
            advantages, returns = trainer.collect(weight)
            if trainer.cuda:
                torch.cuda.synchronize(trainer.device)
            collected = perf_counter()
            losses = trainer.update(advantages, returns)
            updated = perf_counter()
            metrics = {
                "update": update,
                "device": str(trainer.device),
                "opponent_device": str(trainer.opponent_device),
                "precision": "bf16" if trainer.bf16 else "fp32",
                "actions": trainer.actions,
                "environment_actions": trainer.environment_actions,
                "episodes": trainer.episodes,
                "wins": trainer.wins,
                "eliminations": trainer.eliminations,
                "truncated": trainer.truncated,
                "turn_limit_games": trainer.turn_limit_games,
                "win_rate": sum(trainer.recent_wins) / max(1, len(trainer.recent_wins)),
                "mean_return": sum(trainer.recent_returns) / max(1, len(trainer.recent_returns)),
                "steps_per_second": (trainer.environment_actions - actions_before) / (updated - update_started),
                "samples_per_second": config.envs * config.rollout_steps / (updated - update_started),
                "rollout_seconds": collected - update_started,
                "update_seconds": updated - collected,
                "heuristic_weight": weight,
                "elapsed_seconds": trainer.elapsed_seconds + updated - started,
                **losses,
            }
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
            print(
                f"Update {update}/{final_update} | {metrics['device']} {metrics['precision']} | "
                f"{metrics['steps_per_second']:.0f} actions/s | {trainer.episodes} episodes | "
                f"{metrics['win_rate']:.1%} recent wins | rollout {metrics['rollout_seconds']:.2f}s | "
                f"PPO {metrics['update_seconds']:.2f}s",
                flush=True,
            )
            if update % config.snapshot_every == 0:
                trainer._snapshot(update)
            if update == final_update or update % config.checkpoint_every == 0:
                path = config.run_dir / "checkpoints" / f"update-{update:06}.pt"
                trainer.checkpoint(path, update, weight, metrics)
    return checkpoint_path


def _prepare_metrics(path: Path, checkpoint: dict | None) -> None:
    if not path.exists():
        return
    last_update = 0
    repair = None
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            complete = line.endswith(b"\n")
            if not line.strip():
                if not complete:
                    repair = offset, b""
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if complete:
                    raise ValueError(f"Malformed metrics in {path} at byte {offset}") from error
                repair = offset, b""
                break
            if not isinstance(row, dict) or type(row.get("update")) is not int or row["update"] <= last_update:
                raise ValueError(f"Invalid update number in {path} at byte {offset}")
            last_update = row["update"]
            if not complete:
                repair = stream.tell(), b"\n"
        if last_update and checkpoint is None:
            raise ValueError(f"Training metrics already exist in {path.parent}. Use --resume or another run directory.")
        if checkpoint and last_update > checkpoint["update"]:
            raise ValueError("This run has newer metrics than the checkpoint. Resume into a new run directory.")
        if repair:
            offset, suffix = repair
            stream.seek(offset)
            stream.write(suffix)
            stream.truncate()
