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
    Territory("Alaska Range", 0, 106, 126),
    Territory("Great Plains", 0, 214, 202),
    Territory("Boreal Shield", 0, 233, 134),
    Territory("Atlantic Seaboard", 0, 286, 191),
    Territory("Mexican Plateau", 0, 217, 267),
    Territory("Central Isthmus", 0, 267, 301),
    Territory("Greenland", 0, 383, 88),
    Territory("Mackenzie Basin", 0, 174, 111),
    Territory("Cascadia", 0, 164, 192),
    Territory("Caribbean Lowlands", 1, 306, 328),
    Territory("Central Andes", 1, 294, 410),
    Territory("Eastern Amazon", 1, 365, 402),
    Territory("Southern Cone", 1, 321, 497),
    Territory("Iceland", 2, 448, 104),
    Territory("Atlantic Isles", 2, 489, 145),
    Territory("Iberian Plateau", 2, 489, 202),
    Territory("North Sea Coast", 2, 519, 157),
    Territory("Baltic Highlands", 2, 553, 111),
    Territory("Danube Basin", 2, 561, 183),
    Territory("Eastern Plain", 2, 611, 145),
    Territory("Saharan Rim", 3, 493, 271),
    Territory("Nile Valley", 3, 583, 274),
    Territory("Congo Basin", 3, 550, 353),
    Territory("East African Rift", 3, 597, 366),
    Territory("Southern Plateau", 3, 567, 449),
    Territory("Madagascar", 3, 628, 431),
    Territory("Ob Basin", 4, 689, 122),
    Territory("Pacific Siberia", 4, 875, 122),
    Territory("Caspian Steppe", 4, 672, 195),
    Territory("Anatolian Crossroads", 4, 600, 214),
    Territory("Arabian Highlands", 4, 631, 271),
    Territory("Indus and Ganges", 4, 711, 259),
    Territory("Himalayan Plateau", 4, 744, 233),
    Territory("East Asian Rim", 4, 808, 206),
    Territory("Southeast Peninsula", 4, 792, 297),
    Territory("Maritime Asia", 4, 817, 354),
    Territory("Gobi Steppe", 4, 783, 162),
    Territory("Japanese Archipelago", 4, 884, 215),
    Territory("New Guinea Highlands", 5, 894, 377),
    Territory("Western Outback", 5, 836, 445),
    Territory("Eastern Ranges", 5, 908, 464),
    Territory("Aotearoa", 5, 975, 518),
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
