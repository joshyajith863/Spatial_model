"""A small made-up house, for trying the app without a plan of your own."""

from app.models import NormalizedFloorplan, Opening, Point, Room, Wall

T = 0.2  # wall thickness
# name, x0, y0, x1, y1 between wall centre lines (metres)
ROOMS = [("Living Room", 0, 0, 7, 5), ("Kitchen", 7, 0, 11, 5), ("Hallway", 0, 5, 11, 6.5),
         ("Bedroom", 0, 6.5, 4.5, 10.5), ("Bathroom", 4.5, 6.5, 7, 10.5), ("Office", 7, 6.5, 11, 10.5)]
WALLS = [(0, 0, 11, 0), (11, 0, 11, 10.5), (11, 10.5, 0, 10.5), (0, 10.5, 0, 0), (0, 5, 11, 5), (0, 6.5, 11, 6.5),
         (7, 0, 7, 5), (4.5, 6.5, 4.5, 10.5), (7, 6.5, 7, 10.5)]
DOORS = [(11, 5.3, 11, 6.2, 1), (3, 5, 3.9, 5, 4), (8.5, 5, 9.4, 5, 4), (7, 2, 7, 2.9, 6), (2, 6.5, 2.9, 6.5, 5),
         (5.3, 6.5, 6.1, 6.5, 5), (8.5, 6.5, 9.4, 6.5, 5)]
WINDOWS = [(1.5, 0, 4.5, 0, 0), (0, 1.5, 0, 3.5, 3), (8, 0, 10, 0, 0), (1.2, 10.5, 3.2, 10.5, 2),
           (5.3, 10.5, 6.1, 10.5, 2), (8, 10.5, 10, 10.5, 2)]


def house() -> NormalizedFloorplan:
    def opening(kind, x0, y0, x1, y1, wall):
        return Opening(kind=kind, start=Point(x=x0, y=y0), end=Point(x=x1, y=y1),
                       width_m=round(abs(x1 - x0) + abs(y1 - y0), 3), wall_index=wall)

    g = T / 2
    return NormalizedFloorplan(
        source_format="dxf", bounds=(0, 0, 11, 10.5),
        walls=[Wall(start=Point(x=a, y=b), end=Point(x=c, y=d), thickness_m=T) for a, b, c, d in WALLS],
        rooms=[Room(id=f"room_{n}", label=name, label_source="drawing", area_m2=round((x1 - x0 - T) * (y1 - y0 - T), 2),
                    polygon=[Point(x=x, y=y) for x, y in ((x0 + g, y0 + g), (x1 - g, y0 + g),
                                                          (x1 - g, y1 - g), (x0 + g, y1 - g))])
               for n, (name, x0, y0, x1, y1) in enumerate(ROOMS)],
        openings=[opening("door", *d) for d in DOORS] + [opening("window", *w) for w in WINDOWS],
        exits=["room_2"])
