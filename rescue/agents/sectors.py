"""The map is split into sectors. The commander assigns sectors; drones search inside them."""

from __future__ import annotations

from dataclasses import dataclass

from ..sim.world import Cell, World


@dataclass
class Sector:
    id: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2)

    def contains(self, p: tuple[int, int]) -> bool:
        return self.x0 <= p[0] <= self.x1 and self.y0 <= p[1] <= self.y1

    def cells(self):
        for y in range(self.y0, self.y1 + 1):
            for x in range(self.x0, self.x1 + 1):
                yield (x, y)


def make_sectors(size: int, per_side: int = 3) -> list[Sector]:
    step = size // per_side
    sectors = []
    for j in range(per_side):
        for i in range(per_side):
            x0, y0 = i * step, j * step
            x1 = size - 1 if i == per_side - 1 else x0 + step - 1
            y1 = size - 1 if j == per_side - 1 else y0 + step - 1
            sectors.append(Sector(len(sectors), x0, y0, x1, y1))
    return sectors


def sector_summary(world: World, s: Sector) -> dict:
    """What the shared map says about one sector (only what drones have seen)."""
    total = known = fire = 0
    for p in s.cells():
        total += 1
        c = world.known_cell(p)
        if c != Cell.UNKNOWN:
            known += 1
        if c == Cell.FIRE:
            fire += 1
    found = sum(1 for v in world.victims if v.found and s.contains(v.pos))
    dist = abs(s.center[0] - world.base[0]) + abs(s.center[1] - world.base[1])
    # real flight distance on the known map (fire and buildings make detours)
    cx, cy = s.center
    entry = min((p for p in s.cells() if world.passable_known(p)),
                key=lambda p: abs(p[0] - cx) + abs(p[1] - cy), default=None)
    flight = world.path_len(world.base, entry) if entry else None
    return {
        "sector_id": s.id,
        "bounds": s.bounds,
        "explored": round(known / total, 2),
        "known_fire_cells": fire,
        "victims_found_here": found,
        "distance_from_base": dist,
        "flight_from_base": (flight - 1) if flight else None,
    }


def candidate_targets(world: World, drone_pos, area: tuple[int, int, int, int] | None, k: int = 5,
                      exclude: list[tuple[int, int, int, int]] | None = None) -> list[dict]:
    """Code computes the options; the drone agent chooses between them.

    A good target is a reachable cell that will reveal many unknown cells, not too far away.
    """
    n = world.cfg.size
    r = world.cfg.view_radius
    x0, y0, x1, y1 = area if area else (0, 0, n - 1, n - 1)
    def scan(stride: int, min_gain: int):
        pool = []
        for y in range(y0, y1 + 1, stride):
            for x in range(x0, x1 + 1, stride):
                p = (x, y)
                if not world.passable_known(p):
                    continue
                if exclude and any(a[0] <= x <= a[2] and a[1] <= y <= a[3] for a in exclude):
                    continue  # another drone's sector
                gain = 0
                for yy in range(y - r, y + r + 1):
                    for xx in range(x - r, x + r + 1):
                        if 0 <= xx < n and 0 <= yy < n and world.known[yy][xx] == Cell.UNKNOWN:
                            gain += 1
                if gain < min_gain:
                    continue
                manhattan = abs(x - drone_pos[0]) + abs(y - drone_pos[1])
                if manhattan < 2:
                    continue  # already there
                pool.append((gain / (manhattan + 3), gain, manhattan, p))
        return pool

    # coarse search first; when only small unknown pockets are left, look at every cell
    pool = scan(2, 4) or scan(1, 1)
    pool.sort(reverse=True)
    out = []
    for _, gain, _, p in pool[: k * 3]:
        path = world.plan_path(drone_pos, p)
        if path is None:
            continue
        back = world.path_len(p, world.base) or 999
        near_fire = any(
            world.known_cell((p[0] + dx, p[1] + dy)) == Cell.FIRE
            for dx in (-2, -1, 0, 1, 2)
            for dy in (-2, -1, 0, 1, 2)
            if world.in_bounds((p[0] + dx, p[1] + dy))
        )
        out.append(
            {
                "index": len(out),
                "target": p,
                "path_length": len(path) - 1,
                "return_length": back - 1,
                "new_cells_expected": gain,
                "near_known_fire": near_fire,
            }
        )
        if len(out) == k:
            break
    return out
