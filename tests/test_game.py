import json
from random import Random
import unittest

from risk_ai.board import ADJACENCY, BOARD_ID, EDGES, REGION_TERRITORIES, SEA_EDGES, TERRITORIES, WRAP_EDGES, board_data
from risk_ai.game import ACTIONS, ACTION_IDS, Action, Game


class GameTests(unittest.TestCase):
    def test_seeded_games_cover_every_seat_count_and_round_trip(self):
        for players in (3, 4, 5):
            with self.subTest(players=players):
                game = Game(players, seed=71, max_turns=25)
                rng = Random(players)
                visited = set()
                while not game.done:
                    visited.add(game.phase)
                    legal = game.legal_actions()
                    action = rng.choice(legal)
                    if game.phase in ("defend", "occupy"):
                        copy = Game.from_dict(json.loads(json.dumps(game.to_dict())))
                        self.assertEqual(copy.legal_actions(), legal)
                        self.assertEqual(copy.step(action), game.step(action))
                        self.assertEqual(copy.to_dict(), game.to_dict())
                    else:
                        game.step(action)

                self.assertTrue({"claim", "setup", "reinforce", "attack", "defend", "occupy", "fortify"} <= visited)
                self.assertIn(game.outcome, ("conquest", "turn_limit"))
                self.assertEqual(game.legal_actions(), [])

    def test_elimination_forces_trading_then_reinforcement(self):
        owners = [0, 1] + [2] * (len(TERRITORIES) - 2)
        game = Game.from_dict({
            "players": 3, "phase": "attack", "owners": owners,
            "troops": [7] + [1] * (len(TERRITORIES) - 1),
            "hands": [[1, 1, 0], [1, 1, 1], [0, 0, 0]],
        }, seed=0)
        game.step(ACTION_IDS[Action("attack", 0, 1, 3)])
        self.assertEqual((game.player, game.turn_player, game.phase), (1, 0, "defend"))
        game.step(ACTION_IDS[Action("defend", amount=1)])
        self.assertEqual(game.phase, "occupy")
        self.assertEqual(game.minimum_move, 3)
        self.assertEqual(game.step(ACTION_IDS[Action("occupy", amount=1)])["eliminated"], 1)
        self.assertEqual(game.hands[0], [2, 2, 1])
        self.assertEqual([ACTIONS[action].kind for action in game.legal_actions()], ["trade"])
        self.assertEqual(game.step(ACTION_IDS[Action("trade", amount=3)])["bonus"], 4)
        self.assertEqual((game.phase, game.remaining), ("reinforce", 4))
        game.step(ACTION_IDS[Action("deploy", target=1, amount=3)])
        self.assertEqual((game.phase, game.remaining, game.troops[1]), ("attack", 0, 7))

    def test_fortification_allows_connected_nonadjacent_destination(self):
        source, link, target = 0, 1, 4
        owners = [0 if tile in (source, link, target) else 1 for tile in range(len(TERRITORIES))]
        game = Game.from_dict({
            "players": 3, "phase": "fortify", "owners": owners,
            "troops": [7] + [1] * (len(TERRITORIES) - 1),
        })
        self.assertNotIn(target, ADJACENCY[source])
        game.step(ACTION_IDS[Action("fortify", source=source)])
        action = ACTION_IDS[Action("fortify_move", target=target, amount=3)]
        self.assertTrue(game.legal_mask()[action])
        game.step(action)
        self.assertEqual([game.troops[tile] for tile in (source, link, target)], [1, 1, 7])
        self.assertEqual((game.turn_player, game.phase), (1, "reinforce"))

    def test_only_surviving_seat_wins_a_conquest(self):
        owners = [0, 1] + [0] * (len(TERRITORIES) - 2)
        game = Game.from_dict({
            "players": 5, "phase": "attack", "owners": owners,
            "troops": [7] + [1] * (len(TERRITORIES) - 1),
        }, seed=0)
        game.step(ACTION_IDS[Action("attack", 0, 1, 3)])
        game.step(ACTION_IDS[Action("defend", amount=1)])
        game.step(ACTION_IDS[Action("occupy", amount=1)])
        self.assertEqual((game.phase, game.outcome, game.winner), ("finished", "conquest", 0))

    def test_rejects_invalid_import_and_illegal_actions(self):
        game = Game()
        state = game.to_dict()
        state["owners"][0] = 1
        state["troops"][0] = 1
        with self.assertRaisesRegex(ValueError, "rotating order"):
            Game.from_dict(state)
        with self.assertRaisesRegex(ValueError, "illegal"):
            game.step(ACTION_IDS[Action("pass")])
        with self.assertRaisesRegex(ValueError, "integer"):
            game.step(1.0)

    def test_earth_routes_are_connected_and_states_are_board_specific(self):
        self.assertEqual(board_data()["id"], BOARD_ID)
        self.assertEqual(len(TERRITORIES), 42)
        self.assertEqual(tuple(map(len, REGION_TERRITORIES)), (9, 4, 7, 6, 12, 4))
        self.assertEqual(len(EDGES), len(set(EDGES)))
        self.assertTrue(set(WRAP_EDGES) <= set(SEA_EDGES) <= set(EDGES))
        frontier = [0]
        seen = {0}
        for tile in frontier:
            for neighbor in ADJACENCY[tile]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append(neighbor)
        self.assertEqual(len(seen), len(TERRITORIES))

        state = Game().to_dict()
        self.assertEqual(state["board"], BOARD_ID)
        with self.assertRaisesRegex(ValueError, "different board"):
            Game.from_dict(dict(state, board="other-board"))
        state.pop("board")
        self.assertEqual(Game.from_dict(state).to_dict()["board"], BOARD_ID)
        for size, name in ((32, "Meridian board"), (40, "40-territory Earth board")):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, name):
                Game.from_dict(dict(state, owners=state["owners"][:size], troops=state["troops"][:size]))


if __name__ == "__main__":
    unittest.main()
