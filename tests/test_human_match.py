from concurrent.futures import ThreadPoolExecutor
from random import Random
from unittest import TestCase

from risk_ai.arena import BaselineAgent
from risk_ai.game import CLAIM, Game
from risk_ai.match import MatchNotFound, MatchStore, StaleMatch


class HumanMatchTests(TestCase):
    def test_bots_act_up_to_the_human_decision_and_return_labeled_actions(self):
        store = MatchStore()
        match = store.create(5, 2, BaselineAgent("heuristic"), 24)
        self.assertEqual(match["state"]["player"], 2)
        self.assertEqual([event["actor"] for event in match["events"]], [0, 1])
        self.assertTrue(all(action["label"].startswith("Claim ") for action in match["legal_actions"]))

        action = match["legal_actions"][0]
        moved = store.move(match["id"], match["revision"], action["id"])
        self.assertEqual(moved["revision"], 1)
        self.assertEqual(moved["state"]["owners"][action["target"]], 2)
        self.assertEqual([event["actor"] for event in moved["events"]], [0, 1, 2, 3, 4, 0, 1])
        self.assertEqual(store.get(match["id"]), moved)

    def test_illegal_actions_do_not_change_the_match_and_stale_moves_are_rejected(self):
        store = MatchStore()
        match = store.create(3, 1, BaselineAgent("heuristic"), 5)
        occupied = match["state"]["owners"].index(0)
        with self.assertRaisesRegex(ValueError, "illegal"):
            store.move(match["id"], match["revision"], CLAIM[occupied])
        self.assertEqual(store.get(match["id"]), match)
        action = match["legal_actions"][0]["id"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(store.move, match["id"], match["revision"], action) for _ in range(2)]
        self.assertEqual(sum(attempt.exception() is None for attempt in attempts), 1)
        self.assertEqual(sum(isinstance(attempt.exception(), StaleMatch) for attempt in attempts), 1)

    def test_ai_action_budget_can_be_resumed_and_matches_are_isolated(self):
        store = MatchStore(ai_batch_limit=2)
        first = store.create(5, 4, BaselineAgent("random"), 19)
        second = store.create(5, 4, BaselineAgent("random"), 19)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(first["state"], second["state"])
        self.assertTrue(first["paused"])
        self.assertEqual(first["legal_actions"], [])

        with self.assertRaisesRegex(ValueError, "AI player's turn"):
            store.move(first["id"], first["revision"], 0)
        resumed = store.advance(first["id"], first["revision"])
        self.assertFalse(resumed["paused"])
        self.assertEqual(resumed["state"]["player"], 4)
        self.assertEqual(store.get(second["id"]), second)
        with self.assertRaisesRegex(ValueError, "legal moves"):
            store.advance(first["id"], resumed["revision"])
        with self.assertRaises(MatchNotFound):
            store.get("unknown")

    def test_plays_to_completion_with_human_defense_and_dice_events(self):
        store = MatchStore()
        agent = BaselineAgent("random")
        rng = Random(23)
        match = store.create(3, 0, agent, 23)
        phases = set()
        saw_dice = False
        while not match["state"]["done"]:
            if match["paused"]:
                match = store.advance(match["id"], match["revision"])
            else:
                game = Game.from_dict(match["state"], seed=0)
                phases.add(game.phase)
                action = agent.choose_actions([game], rng)[0]
                match = store.move(match["id"], match["revision"], action)
            saw_dice |= any("attack_roll" in event and "Dice" in event["label"] for event in match["events"])

        self.assertTrue({"claim", "setup", "reinforce", "attack", "defend", "fortify"} <= phases)
        self.assertTrue(saw_dice)
        self.assertFalse(match["paused"])
        self.assertEqual(match["legal_actions"], [])
        self.assertLessEqual(len(match["events"]), 60)

    def test_ai_failure_leaves_human_action_and_rng_available_for_retry(self):
        class FlakyAgent:
            name = "test"
            fail = True

            def choose_actions(self, games, rng):
                rng.random()
                if self.fail:
                    raise RuntimeError("test failure")
                return BaselineAgent("random").choose_actions(games, rng)

        agent = FlakyAgent()
        store = MatchStore()
        match = store.create(4, 0, agent, 18)
        action = match["legal_actions"][0]["id"]
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            store.move(match["id"], match["revision"], action)
        self.assertEqual(store.get(match["id"]), match)
        agent.fail = False
        clean = store.create(4, 0, agent, 18)
        expected = store.move(clean["id"], clean["revision"], action)
        retried = store.move(match["id"], match["revision"], action)
        self.assertEqual(expected["state"], retried["state"])
        self.assertEqual(expected["events"], retried["events"])
