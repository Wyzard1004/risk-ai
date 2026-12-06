"""Integration checks across self-play, checkpointing, and state inference."""

import importlib.util
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from risk_ai.arena import BaselineAgent, load_agent, play_game, play_state
from risk_ai.game import Game


class ReplayTests(unittest.TestCase):
    def test_imported_rng_and_compact_replay(self):
        game = Game(3, seed=5)
        random = BaselineAgent("random")
        rng = Random(19)
        while game.phase != "defend":
            game.step(random.choose_actions([game], rng)[0])
        serialized = game.to_dict()
        direct = Game.from_dict(serialized)
        action = game.legal_actions()[-1]
        expected = direct.step(action)

        result = play_state(BaselineAgent("heuristic"), serialized, seed=99, until="action")

        self.assertEqual(result["frames"][-1]["event"], expected)
        self.assertEqual(result["state"], direct.to_dict())
        self.assertNotIn("rng_state", result["frames"][-1]["state"])
        self.assertEqual(game.to_dict(), serialized)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "PyTorch and NumPy required")
class LearningTests(unittest.TestCase):
    def test_run_lock_rejects_concurrent_trainers_and_releases(self):
        from risk_ai.training import TrainConfig, train

        with TemporaryDirectory() as directory:
            config = TrainConfig(run_dir=Path(directory))
            marker = config.run_dir / "marker.pt"

            def attempt_overlap(*_):
                with self.assertRaisesRegex(ValueError, "already locked"):
                    train(config)
                return marker

            with patch("risk_ai.training._train", side_effect=attempt_overlap):
                self.assertEqual(train(config), marker)
            with patch("risk_ai.training._train", return_value=marker):
                self.assertEqual(train(config), marker)

    def test_train_resume_and_sample_two_checkpoints(self):
        from risk_ai.training import TrainConfig, train

        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            common = dict(run_dir=run_dir, envs=4, rollout_steps=24, batch_size=32,
                          epochs=1, width=32, device="cpu", players=(3, 4, 5),
                          max_turns=10, checkpoint_every=1, snapshot_every=1)
            first = train(TrainConfig(updates=1, **common))
            metrics_path = run_dir / "metrics.jsonl"
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write('{"update":')
            second = train(TrainConfig(updates=1, resume=first, **common))

            metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            self.assertEqual([row["update"] for row in metrics], [1, 2])
            self.assertEqual(metrics[-1]["actions"], 192)
            self.assertGreaterEqual(metrics[-1]["environment_actions"], 192)
            self.assertGreater(metrics[-1]["rollout_seconds"], 0)
            self.assertGreater(metrics[-1]["update_seconds"], 0)
            self.assertNotEqual(first, second)
            agents = [load_agent(first, "cpu"), load_agent(second, "cpu"), BaselineAgent("heuristic")]
            result = play_game(agents, seed=10, max_turns=8)
            self.assertTrue(result["state"]["done"])
            self.assertGreater(result["actions"], 32)
