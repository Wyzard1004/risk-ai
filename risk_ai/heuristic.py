"""Domain guidance shared by the baseline agent and PPO policy."""

from .board import ADJACENCY, REGIONS, TERRITORIES
from .game import ACTIONS, Game, move_amount

TERRITORY_REGIONS = tuple(territory.region for territory in TERRITORIES)


def action_scores(game: Game, legal: list[int]) -> list[float]:
    player = game.player
    owners, troops = game.owners, game.troops
    phase = game.phase

    if len(legal) == 1:
        return [0.0]
    if phase == "defend":
        return [float(ACTIONS[index].amount) for index in legal]
    if phase == "trade":
        return [2.0 if ACTIONS[index].kind == "trade" else 0.0 for index in legal]

    if phase == "claim":
        region_owned = [0] * len(REGIONS)
        for territory, owner in enumerate(owners):
            if owner == player:
                region_owned[TERRITORY_REGIONS[territory]] += 1
        scores = []
        for index in legal:
            target = ACTIONS[index].target
            friendly = sum(owners[neighbor] == player for neighbor in ADJACENCY[target])
            scores.append(0.7 * region_owned[TERRITORY_REGIONS[target]] + friendly - 0.15 * len(ADJACENCY[target]))
        return scores

    if phase == "attack":
        remaining_in_region = [0] * len(REGIONS)
        for territory, owner in enumerate(owners):
            if owner != player:
                remaining_in_region[TERRITORY_REGIONS[territory]] += 1
        scores = []
        for index in legal:
            action = ACTIONS[index]
            if action.kind == "pass":
                scores.append(0.0)
                continue
            attacking = troops[action.source] - 1
            defending = troops[action.target]
            region = TERRITORY_REGIONS[action.target]
            advantage = (attacking - 1.35 * defending) / (attacking + defending)
            completion = REGIONS[region].bonus / remaining_in_region[region]
            scores.append(2.8 * advantage + 0.35 * action.amount + 0.3 * completion - 0.65)
        return scores

    threats = [
        max((troops[neighbor] for neighbor in neighbors if owners[neighbor] not in (player, -1)), default=0)
        for neighbors in ADJACENCY
    ]

    if phase in ("setup", "reinforce"):
        return [
            _deployment_score(threats[ACTIONS[index].target], troops[ACTIONS[index].target], ACTIONS[index].amount)
            for index in legal
        ]

    if phase == "occupy":
        source, target = game.pending_source, game.pending_target
        available = troops[source] - 1
        ideal = available * (threats[target] + 1) / (threats[source] + threats[target] + 2)
        return [
            -2.0 * abs(move_amount(ACTIONS[index].amount, game.minimum_move, available) - ideal) / max(available, 1)
            for index in legal
        ]

    if phase == "fortify":
        return [
            min(2.0, 0.3 * (troops[action.source] - threats[action.source] - 1))
            if action.kind == "fortify" else 0.0
            for action in (ACTIONS[index] for index in legal)
        ]

    if phase == "fortify_move":
        source = game.pending_source
        available = troops[source] - 1
        safe = max(1, available - threats[source])
        scores = []
        for index in legal:
            action = ACTIONS[index]
            if action.kind == "pass":
                scores.append(0.0)
                continue
            moved = move_amount(action.amount, 1, available)
            deficit = max(0, threats[action.target] + 2 - troops[action.target])
            benefit = min(moved, deficit) - max(0, moved - safe)
            scores.append(0.2 * benefit - 0.05 * moved)
        return scores

    return [0.0] * len(legal)


def _deployment_score(threat: int, troops: int, amount: int) -> float:
    if not threat:
        return -2.0
    pressure = (threat + 2) / (troops + 2)
    return min(pressure, 3.0) + 0.18 * amount
