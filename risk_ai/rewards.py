"""Reward terms and their default weights for masked PPO."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from .board import REGIONS, REGION_TERRITORIES, TERRITORIES
from .game import Game

TOTAL_REGION_BONUS = sum(region.bonus for region in REGIONS)


@dataclass(frozen=True, slots=True)
class RewardWeights:
    territory_control: float = 0.65
    troop_share: float = 0.20
    regions_controlled: float = 0.30
    victory: float = 1.0
    defeat: float = 1.0
    turn_limit_result: float = 0.25

    @classmethod
    def from_json(cls, path: Path) -> "RewardWeights":
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in values.values()
        ):
            raise ValueError("Reward weights must be a JSON object with finite, nonnegative numbers")
        return cls(**values)


def position_value(game: Game, player: int, weights: RewardWeights) -> float:
    """Bounded reward potential measured from the learner's seat."""
    territory_share = game.owners.count(player) / len(TERRITORIES)
    own_armies = sum(troops for owner, troops in zip(game.owners, game.troops) if owner == player)
    troop_share = own_armies / max(1, sum(game.troops))
    controlled_bonus = sum(
        REGIONS[region].bonus
        for region, territories in enumerate(REGION_TERRITORIES)
        if all(game.owners[territory] == player for territory in territories)
    )
    return (
        weights.territory_control * territory_share
        + weights.troop_share * troop_share
        + weights.regions_controlled * controlled_bonus / TOTAL_REGION_BONUS
    )


def terminal_reward(game: Game, player: int, eliminated: bool, weights: RewardWeights) -> float:
    if game.outcome == "conquest":
        return weights.victory if game.winner == player else -weights.defeat
    if eliminated:
        return -weights.defeat
    if game.outcome == "turn_limit" and game.winner is not None:
        return weights.turn_limit_result if game.winner == player else -weights.turn_limit_result
    return 0.0
