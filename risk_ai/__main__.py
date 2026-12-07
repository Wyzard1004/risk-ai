"""Run Atlas Arena training, evaluation, replays, and the local dashboard."""

import argparse
import json
from pathlib import Path

from . import DEFAULT_RUN_DIRECTORY


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="Train with masked PPO and league self-play",
                                   argument_default=argparse.SUPPRESS)
    training.add_argument("--run-dir", type=Path, help=f"Metrics and checkpoints directory ({DEFAULT_RUN_DIRECTORY})")
    training.add_argument("--updates", type=int, help="Number of PPO updates (100)")
    training.add_argument("--envs", type=int, help="Simultaneous games (96)")
    training.add_argument("--rollout-steps", type=int, help="Learner decisions per game per update (48)")
    training.add_argument("--batch-size", type=int, help="Samples per PPO minibatch (1024)")
    training.add_argument("--epochs", type=int, help="Passes through each rollout (4)")
    training.add_argument("--width", type=int, help="Actor-critic hidden width (256)")
    training.add_argument("--players", type=int, nargs="+", choices=range(3, 6), help="Seat counts to train on (3 4 5)")
    training.add_argument("--device", help="auto, cpu, cuda, or cuda:<index> (auto)")
    training.add_argument("--opponent-device", help="Device for frozen opponents: cpu, same, auto, or cuda:<index> (cpu)")
    training.add_argument("--precision", choices=("auto", "fp32", "bf16"), help="Training precision (auto)")
    training.add_argument("--cpu-threads", type=int, help="PyTorch CPU thread count (1)")
    training.add_argument("--seed", type=int, help="Training seed (0)")
    training.add_argument("--max-turns", type=int, help="Scored game turn limit (200)")
    training.add_argument("--max-actions", type=int, help="Safety cap on actions per game (20000)")
    training.add_argument("--learning-rate", type=float, help="Adam learning rate (0.0003)")
    training.add_argument("--heuristic-weight", type=float, help="Initial heuristic logit weight (0.8)")
    training.add_argument("--final-heuristic-weight", type=float, help="Heuristic logit weight after decay (0)")
    training.add_argument("--heuristic-decay-updates", type=int, help="Updates over which to anneal the heuristic (100)")
    training.add_argument("--checkpoint-every", type=int, help="Checkpoint interval in updates (10)")
    training.add_argument("--snapshot-every", type=int, help="Frozen league snapshot interval in updates (5)")
    training.add_argument("--league-size", type=int, help="Recent frozen policies available for new matches (4)")
    training.add_argument("--opponent", dest="opponents", action="append", help="Fixed opponent .pt, heuristic, or random. Repeat for more seats")
    training.add_argument("--resume", type=Path, help="Resume network and optimizer from a .pt file")
    training.add_argument("--rewards", type=Path, help="JSON overrides for reward weights")

    arena = commands.add_parser("arena", help="Evaluate mixed-model matches with rotating seats")
    arena.add_argument("--agents", nargs="+", required=True, help="Checkpoint paths, heuristic, or random")
    arena.add_argument("--players", type=int, choices=range(3, 6), default=3, help="Fill any unused seats with the heuristic agent")
    arena.add_argument("--games", type=int, default=12)
    arena.add_argument("--parallel", type=int, default=12)
    arena.add_argument("--max-turns", type=int, default=200)
    arena.add_argument("--max-actions", type=int, default=20_000)
    arena.add_argument("--seed", type=int, default=0)
    arena.add_argument("--device", default="cpu")
    arena.add_argument("--greedy", action="store_true", help="Take the highest-scoring legal model action")
    arena.add_argument("--replay", type=Path, help="Export a separate sample game with replay frames")
    arena.add_argument("--output", type=Path, help="Save tournament results to JSON")

    state = commands.add_parser("play-state", help="Run a model from a game-state JSON file")
    state.add_argument("state", type=Path)
    state.add_argument("--agent", default="heuristic", help="Checkpoint path, heuristic, or random")
    state.add_argument("--until", choices=("action", "phase", "turn", "game"), default="turn")
    state.add_argument("--max-actions", type=int, default=20_000, help="Stop after this many actions (20000)")
    state.add_argument("--seed", type=int, default=0)
    state.add_argument("--device", default="cpu")
    state.add_argument("--greedy", action="store_true")
    state.add_argument("--output", type=Path, help="Save the resulting state and replay frames to JSON")

    dashboard = commands.add_parser("dashboard", help="Start the browser dashboard")
    dashboard.add_argument("--run-dir", type=Path, default=Path(DEFAULT_RUN_DIRECTORY))
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--device", default="cpu")

    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            from .rewards import RewardWeights
            from .training import TrainConfig, train

            settings = vars(args).copy()
            settings.pop("command")
            reward_path = settings.pop("rewards", None)
            for field in ("players", "opponents"):
                if field in settings:
                    settings[field] = tuple(settings[field])
            weights = RewardWeights.from_json(reward_path) if reward_path else None
            checkpoint = train(TrainConfig(**settings), weights)
            print(f"Saved {checkpoint}")
        elif args.command == "arena":
            _run_arena(args)
        elif args.command == "play-state":
            from .arena import load_agent, play_state

            state_data = json.loads(args.state.read_text(encoding="utf-8-sig"))
            agent = load_agent(args.agent, args.device, greedy=args.greedy)
            result = play_state(agent, state_data, seed=args.seed, until=args.until, max_actions=args.max_actions)
            _write_json(result, args.output)
        else:
            from .dashboard import serve

            serve(args.run_dir, args.host, args.port, args.device)
    except (ModuleNotFoundError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


def _run_arena(args: argparse.Namespace) -> None:
    from .arena import load_agent, play_game, tournament

    if len(args.agents) > args.players:
        raise ValueError("There are more agent specifications than player seats")
    specs = args.agents + ["heuristic"] * (args.players - len(args.agents))
    loaded = {spec: load_agent(spec, args.device, greedy=args.greedy) for spec in dict.fromkeys(specs)}
    agents = [loaded[spec] for spec in specs]
    limits = {"seed": args.seed, "max_turns": args.max_turns, "max_actions": args.max_actions}
    result = tournament(agents, games=args.games, parallel=args.parallel, **limits)
    _write_json(result, args.output)
    if args.replay:
        _write_json(play_game(agents, **limits), args.replay)


def _write_json(payload: dict, path: Path | None) -> None:
    output = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if path is None:
        print(output)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
