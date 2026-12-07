"""An independent Earth board with geographic regions and custom routes."""

from dataclasses import asdict, dataclass

from ._coastlines import COASTLINES

BOARD_ID = "earth-42-v1"


@dataclass(frozen=True, slots=True)
class Territory:
    name: str
    region: int
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Region:
    name: str
    bonus: int
    color: str
    outline: tuple[tuple[int, int], ...]
    islands: tuple[tuple[tuple[int, int], ...], ...]


def _region(index: int, name: str, bonus: int, color: str) -> Region:
    outline, *islands = COASTLINES[index]
    return Region(name, bonus, color, outline, tuple(islands))


REGIONS = (
    _region(0, "North America", 4, "#ad663b"),
    _region(1, "South America", 3, "#577944"),
    _region(2, "Europe", 4, "#576c96"),
    _region(3, "Africa", 4, "#bc8d39"),
    _region(4, "Asia", 6, "#4b827a"),
    _region(5, "Oceania", 3, "#966779"),
)

TERRITORIES = (
    Territory("Alaska", 0, 106, 126),
    Territory("Ontario", 0, 257, 168),
    Territory("Quebec", 0, 289, 142),
    Territory("Eastern United States", 0, 286, 191),
    Territory("Western United States", 0, 191, 212),
    Territory("Central America", 0, 267, 301),
    Territory("Greenland", 0, 383, 88),
    Territory("Northwest Territory", 0, 174, 111),
    Territory("Alberta", 0, 188, 162),
    Territory("Venezuela", 1, 306, 328),
    Territory("Peru", 1, 294, 410),
    Territory("Brazil", 1, 365, 402),
    Territory("Argentina", 1, 321, 497),
    Territory("Iceland", 2, 448, 104),
    Territory("Great Britain", 2, 489, 145),
    Territory("Western Europe", 2, 489, 202),
    Territory("Northern Europe", 2, 519, 157),
    Territory("Scandinavia", 2, 553, 111),
    Territory("Southern Europe", 2, 561, 183),
    Territory("Ukraine", 2, 599, 174),
    Territory("North Africa", 3, 493, 271),
    Territory("Egypt", 3, 583, 274),
    Territory("Central Africa", 3, 550, 353),
    Territory("East Africa", 3, 597, 366),
    Territory("South Africa", 3, 567, 449),
    Territory("Madagascar", 3, 628, 431),
    Territory("Siberia", 4, 716, 119),
    Territory("Kamchatka", 4, 940, 145),
    Territory("Afghanistan", 4, 686, 222),
    Territory("Ural", 4, 670, 141),
    Territory("Middle East", 4, 631, 271),
    Territory("India", 4, 711, 259),
    Territory("Mongolia", 4, 777, 176),
    Territory("Yakutsk", 4, 858, 111),
    Territory("South East Asia", 4, 792, 297),
    Territory("China", 4, 817, 238),
    Territory("Irkutsk", 4, 798, 144),
    Territory("Japan", 4, 884, 215),
    Territory("New Guinea", 5, 894, 377),
    Territory("Western Australia", 5, 836, 445),
    Territory("Eastern Australia", 5, 908, 464),
    Territory("Indonesia", 5, 809, 382),
)

# Route endpoints are territory indices. Every route is bidirectional.
LAND_EDGES = (
    (0, 1), (0, 7), (0, 8), (1, 2), (1, 3), (1, 4), (1, 7), (1, 8), (2, 3), (2, 7),
    (3, 4), (4, 5), (4, 8), (5, 9), (9, 10), (9, 11), (10, 11), (10, 12), (11, 12),
    (15, 16), (15, 18), (16, 18), (17, 18), (17, 19), (18, 19), (19, 26), (19, 28), (19, 29),
    (20, 21), (20, 22), (21, 22), (21, 23), (22, 23), (22, 24), (23, 24),
    (26, 27), (26, 28), (26, 32), (26, 36), (27, 33), (27, 36), (28, 29), (28, 30), (28, 31),
    (28, 32), (29, 30), (30, 31), (31, 32), (31, 34), (32, 33), (32, 34), (32, 36), (33, 34),
    (33, 36), (39, 40),
)
SEA_EDGES = (
    (0, 27), (2, 6), (3, 14), (6, 13), (11, 24), (13, 14), (13, 17), (14, 15), (14, 16), (15, 20),
    (16, 17), (18, 29), (21, 30), (23, 25), (24, 25), (25, 35), (27, 37), (33, 37), (34, 35),
    (35, 37), (35, 38), (35, 39), (38, 39), (38, 40), (40, 41),
)
WRAP_EDGES = ((0, 27),)
EDGES = tuple(sorted(LAND_EDGES + SEA_EDGES))


def _build_adjacency() -> tuple[tuple[int, ...], ...]:
    neighbors: list[list[int]] = [[] for _ in TERRITORIES]
    for source, target in EDGES:
        neighbors[source].append(target)
        neighbors[target].append(source)
    return tuple(tuple(sorted(items)) for items in neighbors)


ADJACENCY = _build_adjacency()
REGION_TERRITORIES = tuple(
    tuple(index for index, tile in enumerate(TERRITORIES) if tile.region == region)
    for region in range(len(REGIONS))
)


def board_data() -> dict:
    return {
        "id": BOARD_ID,
        "territories": [dict(id=index, **asdict(tile)) for index, tile in enumerate(TERRITORIES)],
        "regions": [dict(id=index, **asdict(region)) for index, region in enumerate(REGIONS)],
        "edges": EDGES,
        "sea_edges": SEA_EDGES,
        "wrap_edges": WRAP_EDGES,
    }
