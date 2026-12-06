"""The Meridian atlas and its sea lanes."""

from dataclasses import asdict, dataclass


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


REGIONS = (
    Region("Aster Isles", 2, "#ad663b", (
        (45, 188), (61, 133), (119, 90), (179, 85), (204, 58), (264, 89),
        (276, 133), (258, 182), (222, 208), (193, 263), (132, 264),
        (113, 221), (68, 218),
    )),
    Region("Verdant Reach", 2, "#577944", (
        (118, 341), (155, 303), (214, 306), (248, 329), (287, 338), (324, 372),
        (316, 418), (289, 436), (272, 477), (237, 506), (226, 549),
        (191, 535), (177, 488), (140, 454), (144, 406),
    )),
    Region("Iron Coast", 3, "#576c96", (
        (337, 150), (370, 118), (384, 84), (430, 62), (465, 91), (512, 82),
        (551, 112), (552, 162), (572, 198), (541, 236), (493, 230),
        (463, 254), (413, 242), (395, 218), (352, 213),
    )),
    Region("Saffron Basin", 3, "#bc8d39", (
        (372, 339), (413, 303), (449, 315), (484, 281), (532, 302), (575, 307),
        (616, 340), (606, 373), (625, 417), (601, 459), (556, 473),
        (543, 517), (493, 523), (464, 495), (429, 475), (421, 444),
        (388, 422), (398, 387),
    )),
    Region("Jade Expanse", 4, "#4b827a", (
        (599, 127), (632, 91), (684, 81), (711, 52), (759, 61), (795, 89),
        (835, 73), (891, 101), (906, 135), (942, 174), (953, 227), (905, 254),
        (880, 291), (827, 291), (798, 315), (748, 304), (724, 271),
        (680, 269), (659, 236), (615, 218), (626, 172),
    )),
    Region("Coral Crown", 2, "#966779", (
        (691, 453), (730, 408), (774, 405), (805, 372), (850, 380), (877, 401),
        (923, 403), (958, 432), (935, 467), (944, 498), (908, 538),
        (856, 530), (823, 558), (780, 541), (739, 512), (717, 515),
    )),
)

TERRITORIES = (
    Territory("Gannet", 0, 102, 158),
    Territory("Windward", 0, 187, 119),
    Territory("Kingswake", 0, 235, 160),
    Territory("Bracken Bay", 0, 151, 195),
    Territory("Low Aster", 0, 168, 235),
    Territory("Fernbank", 1, 176, 351),
    Territory("Rainmarch", 1, 247, 354),
    Territory("Shaleport", 1, 284, 401),
    Territory("Canopy", 1, 185, 429),
    Territory("Sunroot", 1, 216, 498),
    Territory("Frostmere", 2, 416, 116),
    Territory("Greyhaven", 2, 501, 124),
    Territory("Anvil Bay", 2, 385, 175),
    Territory("Northgate", 2, 456, 179),
    Territory("Redoubt", 2, 518, 200),
    Territory("Glass Wells", 3, 432, 354),
    Territory("Ochre Steppe", 3, 508, 329),
    Territory("Morrow Dunes", 3, 565, 373),
    Territory("Emberwell", 3, 452, 419),
    Territory("Salt Meridian", 3, 520, 471),
    Territory("Wintergrass", 4, 671, 132),
    Territory("Cloudpine", 4, 749, 105),
    Territory("Kestrel Sound", 4, 860, 128),
    Territory("Jade Gate", 4, 687, 209),
    Territory("Longriver", 4, 780, 189),
    Territory("Dawnstrand", 4, 894, 211),
    Territory("Pearl Delta", 4, 789, 265),
    Territory("Shellwater", 5, 753, 452),
    Territory("Lantern Isle", 5, 816, 422),
    Territory("East Shoal", 5, 902, 443),
    Territory("Cinder Cay", 5, 802, 509),
    Territory("Blueglass", 5, 890, 502),
)

# Each route is bidirectional. Cross-region routes are sea lanes.
EDGES = (
    (0, 1), (0, 3), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4),
    (5, 6), (5, 8), (6, 7), (6, 8), (7, 9), (8, 9),
    (10, 11), (10, 12), (10, 13), (11, 13), (11, 14), (12, 13), (13, 14),
    (15, 16), (15, 18), (16, 17), (16, 18), (17, 18), (17, 19), (18, 19),
    (20, 21), (20, 23), (21, 22), (21, 24), (22, 24), (22, 25), (23, 24),
    (23, 26), (24, 25), (24, 26), (25, 26),
    (27, 28), (27, 30), (28, 29), (28, 30), (29, 31), (30, 31),
    (0, 22), (2, 10), (4, 5), (6, 12), (7, 15), (11, 20), (14, 16),
    (14, 23), (17, 23), (19, 27), (25, 29), (26, 28),
)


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
        "territories": [dict(id=index, **asdict(tile)) for index, tile in enumerate(TERRITORIES)],
        "regions": [dict(id=index, **asdict(region)) for index, region in enumerate(REGIONS)],
        "edges": EDGES,
    }
