"""An independent Earth board with geographic regions and custom routes."""

from dataclasses import asdict, dataclass

from ._coastlines import COASTLINES

BOARD_ID = "earth-40-v1"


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
    Territory("Pacific Cordillera", 0, 106, 126),
    Territory("Great Plains", 0, 214, 202),
    Territory("Boreal Shield", 0, 233, 134),
    Territory("Atlantic Seaboard", 0, 286, 191),
    Territory("Mexican Plateau", 0, 217, 267),
    Territory("Central Isthmus", 0, 267, 301),
    Territory("Greenland", 0, 383, 88),
    Territory("Caribbean Lowlands", 1, 306, 328),
    Territory("Pacific Andes", 1, 292, 400),
    Territory("Amazon Basin", 1, 328, 377),
    Territory("Brazilian Highlands", 1, 369, 423),
    Territory("Paraná Basin", 1, 344, 468),
    Territory("Southern Cone", 1, 308, 529),
    Territory("Atlantic Isles", 2, 489, 145),
    Territory("Iberian Plateau", 2, 489, 202),
    Territory("North Sea Coast", 2, 519, 157),
    Territory("Baltic Highlands", 2, 553, 111),
    Territory("Danube Basin", 2, 561, 183),
    Territory("Eastern Plain", 2, 611, 145),
    Territory("Maghreb Coast", 3, 489, 233),
    Territory("Western Sahel", 3, 486, 293),
    Territory("Guinea Coast", 3, 483, 328),
    Territory("Congo Basin", 3, 561, 366),
    Territory("Nile Valley", 3, 583, 274),
    Territory("East African Rift", 3, 597, 366),
    Territory("Southern Plateau", 3, 567, 449),
    Territory("West Siberia", 4, 689, 122),
    Territory("Pacific Siberia", 4, 875, 122),
    Territory("Caspian Steppe", 4, 672, 195),
    Territory("Anatolian Crossroads", 4, 600, 214),
    Territory("Arabian Highlands", 4, 631, 271),
    Territory("Indus and Ganges", 4, 711, 259),
    Territory("Himalayan Plateau", 4, 744, 233),
    Territory("East Asian Rim", 4, 808, 206),
    Territory("Southeast Peninsula", 4, 792, 297),
    Territory("Maritime Asia", 4, 817, 354),
    Territory("New Guinea Highlands", 5, 894, 377),
    Territory("Western Outback", 5, 836, 445),
    Territory("Eastern Ranges", 5, 908, 464),
    Territory("Aotearoa", 5, 975, 518),
)

# Route endpoints are territory indices. Every route is bidirectional.
LAND_EDGES = (
    (0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (4, 5), (5, 7),
    (7, 8), (7, 9), (8, 9), (8, 10), (8, 11), (9, 10), (10, 11), (11, 12),
    (14, 15), (15, 16), (15, 17), (16, 17), (16, 18), (17, 18), (18, 26), (18, 28), (18, 29),
    (19, 20), (19, 23), (20, 21), (20, 23), (21, 22), (22, 23), (22, 24), (22, 25),
    (23, 24), (23, 29), (24, 25),
    (26, 27), (26, 28), (26, 32), (26, 33), (27, 33), (28, 29), (28, 30), (28, 31),
    (28, 32), (29, 30), (30, 31), (31, 32), (32, 33), (32, 34), (33, 34), (34, 35), (37, 38),
)
SEA_EDGES = (
    (0, 27), (2, 6), (3, 13), (6, 13), (10, 21), (13, 15), (14, 19), (17, 29),
    (24, 30), (35, 36), (35, 37), (36, 37), (36, 38), (38, 39),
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
