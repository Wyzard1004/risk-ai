"""Local dashboard for training, AI matches, and state editing."""

from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random
from urllib.parse import urlparse

from . import DEFAULT_RUN_DIRECTORY
from .board import board_data
from .game import Game
from .match import MatchNotFound, MatchStore, StaleMatch


STATIC = Path(__file__).parent / "static"
ASSETS = {"/": "index.html", **{f"/{name}": name for name in ("style.css", "app.js", "play.js", "editor.js", "editor.css")}}
POST_ROUTES = (
    "/api/replay", "/api/state/step", "/api/state/example", "/api/state/validate",
    "/api/play/new", "/api/play/move", "/api/play/advance",
)
BUILTINS = ("heuristic", "random")
PREVIEW_SEED = 24
REPLAY_LIMIT = 12_000
BODY_LIMIT = 1_000_000
METRICS_TAIL_BYTES = 512_000
METRICS_LIMIT = 1_000
DISPLAY_FIELDS = (
    "owners",
    "troops",
    "players",
    "player",
    "turn_player",
    "phase",
    "turn",
    "winner",
    "done",
)


def _metrics(run_dir: Path) -> list[dict]:
    try:
        with (run_dir / "metrics.jsonl").open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - METRICS_TAIL_BYTES)
            stream.seek(start)
            if start:
                stream.readline()
            lines = stream.read(METRICS_TAIL_BYTES).splitlines()[-METRICS_LIMIT:]
    except FileNotFoundError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _checkpoints(run_dir: Path) -> list[dict]:
    checkpoints = []
    for path in (run_dir / "checkpoints").glob("*.pt"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if path.is_file():
            checkpoints.append({"name": path.name, "bytes": stat.st_size, "modified": stat.st_mtime})
    return sorted(checkpoints, key=lambda row: (row["modified"], row["name"]), reverse=True)


@lru_cache(maxsize=6)
def _cached_agent(spec: str, device: str, modified_ns: int):
    from .arena import load_agent

    return load_agent(spec, device=device)


def _agent(run_dir: Path, spec: str, device: str):
    if not isinstance(spec, str):
        raise ValueError("Choose a policy from the model list.")
    if spec in BUILTINS:
        return _cached_agent(spec, device, 0)
    if not spec.endswith(".pt") or "/" in spec or "\\" in spec:
        raise ValueError("Choose a checkpoint from the model list.")
    root = (run_dir / "checkpoints").resolve()
    path = (root / spec).resolve()
    if path.parent != root or not path.is_file():
        raise ValueError("This checkpoint is no longer available.")
    return _cached_agent(str(path), device, path.stat().st_mtime_ns)


def _integer(payload: dict, field: str, default: int, minimum: int, maximum: int) -> int:
    value = payload.get(field, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{field} must be an integer from {minimum} to {maximum}.")
    return value


def _compact_replay(result: dict) -> dict:
    for frame in result["frames"]:
        state = frame["state"]
        frame["state"] = {key: state[key] for key in DISPLAY_FIELDS if key in state}
    return result


def _replay(run_dir: Path, device: str, payload: dict) -> dict:
    from .arena import play_game

    seats = _integer(payload, "players", 3, 3, 5)
    seed = _integer(payload, "seed", PREVIEW_SEED, 0, 2**32 - 1)
    first = _agent(run_dir, payload.get("first", "heuristic"), device)
    second = _agent(run_dir, payload.get("second", "random"), device)
    agents = [first if seat % 2 == 0 else second for seat in range(seats)]
    result = play_game(agents, seed=seed, max_actions=REPLAY_LIMIT)
    result["agents"] = [
        payload.get("first", "heuristic") if seat % 2 == 0 else payload.get("second", "random")
        for seat in range(seats)
    ]
    return _compact_replay(result)


def _state_step(run_dir: Path, device: str, payload: dict) -> dict:
    from .arena import play_state

    raw_state = payload.get("state")
    if not isinstance(raw_state, dict):
        raise ValueError("The position is missing board and game details.")
    seed = _integer(payload, "seed", PREVIEW_SEED, 0, 2**32 - 1)
    until = payload.get("until", "action")
    if until not in ("action", "phase", "turn", "game"):
        raise ValueError("Choose action, phase, turn, or game.")
    agent = _agent(run_dir, payload.get("agent", "heuristic"), device)
    limit = REPLAY_LIMIT if until == "game" else 512
    return _compact_replay(play_state(agent, raw_state, seed=seed, until=until, max_actions=limit))


def _opening(players: int, seed: int) -> dict:
    game = Game(players=players, seed=seed)
    rng = Random(seed)
    while game.phase in ("claim", "setup"):
        game.step(rng.choice(game.legal_actions()))
    return game.to_dict()


def _handler(run_dir: Path, device: str) -> type[BaseHTTPRequestHandler]:
    matches = MatchStore()

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            compressed = len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
            if compressed:
                body = gzip.compress(body, compresslevel=3)
            self.send_response(status.value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self._send(body, "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            route = urlparse(self.path).path
            if route in ASSETS:
                asset = STATIC / ASSETS[route]
                content_type = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
                self._send(asset.read_bytes(), f"{content_type}; charset=utf-8")
            elif route == "/api/overview":
                self._json({"run": run_dir.name, "metrics": _metrics(run_dir), "checkpoints": _checkpoints(run_dir)})
            elif route == "/api/board":
                self._json({"board": board_data(), "opening": _opening(players=3, seed=PREVIEW_SEED)})
            elif route.startswith("/api/play/"):
                try:
                    self._json(matches.get(route.removeprefix("/api/play/")))
                except (MatchNotFound, ValueError) as exc:
                    self._json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            else:
                self._json({"error": "This route does not exist."}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            route = urlparse(self.path).path
            if route not in POST_ROUTES:
                self._json({"error": "This route does not exist."}, HTTPStatus.NOT_FOUND)
                return
            if self.headers.get_content_type() != "application/json":
                self._json({"error": "Send a JSON request body."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= BODY_LIMIT:
                    raise ValueError("The JSON body must be between 1 byte and 1 MB.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("The JSON body must be an object.")
                if route == "/api/replay":
                    result = _replay(run_dir, device, payload)
                elif route == "/api/state/step":
                    result = _state_step(run_dir, device, payload)
                elif route == "/api/play/new":
                    seats = _integer(payload, "players", 3, 3, 5)
                    human = _integer(payload, "human_seat", 0, 0, seats - 1)
                    seed = _integer(payload, "seed", PREVIEW_SEED, 0, 2**32 - 1)
                    agent = _agent(run_dir, payload.get("agent", "heuristic"), device)
                    result = matches.create(seats, human, agent, seed)
                elif route == "/api/play/move":
                    result = matches.move(payload.get("id"), payload.get("revision"), payload.get("action_id"))
                elif route == "/api/play/advance":
                    result = matches.advance(payload.get("id"), payload.get("revision"))
                elif route == "/api/state/validate":
                    raw_state = payload.get("state")
                    if not isinstance(raw_state, dict):
                        raise ValueError("The position is missing board and game details.")
                    game = Game.from_dict(raw_state, seed=None if "rng_state" in raw_state else PREVIEW_SEED)
                    result = {"state": game.to_dict()}
                else:
                    seats = _integer(payload, "players", 3, 3, 5)
                    seed = _integer(payload, "seed", PREVIEW_SEED, 0, 2**32 - 1)
                    result = {"state": _opening(seats, seed)}
            except MatchNotFound as exc:
                self._json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except StaleMatch as exc:
                self._json({"error": str(exc)}, HTTPStatus.CONFLICT)
                return
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except (OSError, RuntimeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._json(result)

        def log_message(self, pattern: str, *args: object) -> None:
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                super().log_message(pattern, *args)

    return DashboardHandler


def serve(run_dir: str | Path = DEFAULT_RUN_DIRECTORY, host: str = "127.0.0.1", port: int = 8765, device: str = "cpu") -> None:
    """Serve a dashboard for the given training run until interrupted."""
    with ThreadingHTTPServer((host, port), _handler(Path(run_dir).resolve(), device)) as server:
        print(f"Atlas Arena dashboard at http://{host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIRECTORY, help="Directory containing metrics.jsonl and checkpoints/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--device", default="cpu", help="PyTorch device for loading policies")
    args = parser.parse_args()
    serve(args.run_dir, args.host, args.port, args.device)


if __name__ == "__main__":
    main()
