"""The disaster-area simulation. Plain Python, no AI.

The world is a grid. Each drone sees only a small radius around itself.
What the drones have seen is collected in a shared map (the team's memory).
The simulation emits *events*; the agents are only called when something happens.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum

from .pathfinding import astar

# ---------------------------------------------------------------- cell types


class Cell(IntEnum):
    UNKNOWN = -1  # only used in the shared map
    EMPTY = 0
    BUILDING = 1
    FIRE = 2
    BASE = 3


# ---------------------------------------------------------------- config


@dataclass
class WorldConfig:
    size: int = 30
    n_drones: int = 4
    n_victims: int = 10
    n_buildings: int = 45          # building blocks (2x2 to 3x3 each)
    n_fire_starts: int = 3
    fire_spread_every: int = 5     # steps between fire spread rounds
    fire_spread_prob: float = 0.12 # chance a burning cell ignites each neighbour
    view_radius: int = 3
    battery_max: float = 100.0
    battery_per_move: float = 0.8
    battery_per_idle: float = 0.2
    recharge_per_step: float = 12.0
    max_steps: int = 600
    seed: int = 0
    # what goes wrong during the mission (this is what the team has to adapt to)
    failures: int = 1                         # drones that break down during the mission
    failure_window: tuple[int, int] = (15, 50)  # steps in which the breakdowns happen
    victim_clusters: int = 2                  # 0 = victims spread out; k = victims grouped around k spots


# ---------------------------------------------------------------- entities


@dataclass
class Victim:
    id: int
    pos: tuple[int, int]
    found: bool = False
    found_step: int | None = None
    found_by: int | None = None


@dataclass
class Drone:
    id: int
    pos: tuple[int, int]
    battery: float
    alive: bool = True
    target: tuple[int, int] | None = None
    path: list[tuple[int, int]] = field(default_factory=list)
    mode: str = "idle"              # idle | moving | returning | charging | holding | trapped | lost
    area: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1 (inclusive)
    note: str = ""                  # last reason / message, for the display
    lost_reason: str = ""


@dataclass
class Event:
    kind: str          # start, target_reached, victim_found, low_battery, path_blocked,
                       # fire_near, drone_lost, charged, replan
    drone_id: int | None
    step: int
    detail: str = ""

    def __str__(self) -> str:
        who = f"drone {self.drone_id}" if self.drone_id is not None else "world"
        return f"[{self.step:>4}] {self.kind:<14} {who}: {self.detail}"


# ---------------------------------------------------------------- world


class World:
    LOW_BATTERY = 30.0

    def __init__(self, cfg: WorldConfig | None = None):
        self.cfg = cfg or WorldConfig()
        self.rng = random.Random(self.cfg.seed)
        n = self.cfg.size
        self.step_count = 0
        self.grid = [[Cell.EMPTY for _ in range(n)] for _ in range(n)]
        self.known = [[Cell.UNKNOWN for _ in range(n)] for _ in range(n)]
        self.base = (n // 2, n // 2)
        self._build_map()
        self.drones = [
            Drone(id=i, pos=self.base, battery=self.cfg.battery_max)
            for i in range(self.cfg.n_drones)
        ]
        self.victims = self._place_victims()
        # breakdowns are decided at the start, so the same seed always gives the same mission
        lo, hi = self.cfg.failure_window
        broken = self.rng.sample(range(self.cfg.n_drones), min(self.cfg.failures, self.cfg.n_drones - 1))
        self.breakdowns = {self.rng.randint(lo, hi): d for d in broken}
        self.events: list[Event] = []
        self.log: list[Event] = []
        self._low_battery_warned: set[int] = set()
        self._reveal_all()
        self._emit("start", None, "mission started")

    # -------------------------------------------------------------- map setup

    def _free(self, x: int, y: int) -> bool:
        return self.in_bounds((x, y)) and self.grid[y][x] == Cell.EMPTY

    def _build_map(self) -> None:
        n = self.cfg.size
        bx, by = self.base
        for _ in range(self.cfg.n_buildings):
            w, h = self.rng.randint(2, 3), self.rng.randint(2, 3)
            x, y = self.rng.randint(0, n - w), self.rng.randint(0, n - h)
            if abs(x - bx) < 5 and abs(y - by) < 5:
                continue  # keep the base area open
            for yy in range(y, y + h):
                for xx in range(x, x + w):
                    self.grid[yy][xx] = Cell.BUILDING
        self.grid[by][bx] = Cell.BASE
        # fire starts away from the base
        started = 0
        while started < self.cfg.n_fire_starts:
            x, y = self.rng.randint(0, n - 1), self.rng.randint(0, n - 1)
            if self._free(x, y) and abs(x - bx) + abs(y - by) > n // 3:
                self.grid[y][x] = Cell.FIRE
                started += 1
        # make sure the whole map is reachable from the base: open any sealed pockets
        self._open_sealed_pockets()

    def _open_sealed_pockets(self) -> None:
        n = self.cfg.size
        seen = self._flood(self.base)
        for y in range(n):
            for x in range(n):
                if self.grid[y][x] == Cell.EMPTY and (x, y) not in seen:
                    # knock down the building cell between this pocket and the reachable area
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if self.in_bounds((nx, ny)) and self.grid[ny][nx] == Cell.BUILDING:
                            self.grid[ny][nx] = Cell.EMPTY
                            break
                    seen = self._flood(self.base)

    def _flood(self, start: tuple[int, int]) -> set[tuple[int, int]]:
        stack, seen = [start], {start}
        while stack:
            x, y = stack.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p = (x + dx, y + dy)
                if p not in seen and self.in_bounds(p) and self.grid[p[1]][p[0]] in (Cell.EMPTY, Cell.BASE):
                    seen.add(p)
                    stack.append(p)
        return seen

    def _place_victims(self) -> list[Victim]:
        reachable = sorted(self._flood(self.base) - {self.base})
        far = [p for p in reachable if abs(p[0] - self.base[0]) + abs(p[1] - self.base[1]) > 6]
        k = self.cfg.victim_clusters
        if k <= 0:
            picks = self.rng.sample(far, self.cfg.n_victims)
        else:
            # victims grouped around k spots far from base (a collapsed building, a neighbourhood)
            spots = self.rng.sample([p for p in far if abs(p[0] - self.base[0]) + abs(p[1] - self.base[1]) > 10], k)
            picks = []
            for i in range(self.cfg.n_victims):
                cx, cy = spots[i % k]
                near = [p for p in far if abs(p[0] - cx) + abs(p[1] - cy) <= 5 and p not in picks]
                picks.append(self.rng.choice(near or [p for p in far if p not in picks]))
        return [Victim(id=i, pos=p) for i, p in enumerate(picks)]

    # -------------------------------------------------------------- helpers

    def in_bounds(self, p: tuple[int, int]) -> bool:
        return 0 <= p[0] < self.cfg.size and 0 <= p[1] < self.cfg.size

    def cell(self, p: tuple[int, int]) -> Cell:
        return Cell(self.grid[p[1]][p[0]])

    def known_cell(self, p: tuple[int, int]) -> Cell:
        return Cell(self.known[p[1]][p[0]])

    def passable_known(self, p: tuple[int, int]) -> bool:
        """Planning uses the *shared map*: unknown cells are assumed passable."""
        c = self.known_cell(p)
        return c in (Cell.UNKNOWN, Cell.EMPTY, Cell.BASE)

    def near_known_fire(self, p: tuple[int, int]) -> bool:
        x, y = p
        return any(self.in_bounds(q) and self.known[q[1]][q[0]] == Cell.FIRE
                   for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))

    def plan_path(self, start, goal) -> list[tuple[int, int]] | None:
        """Prefer routes that keep one cell away from known fire; fall back to any passable route."""
        safe = astar(start, goal, self.cfg.size,
                     lambda p: self.passable_known(p) and (p == start or not self.near_known_fire(p)))
        return safe or astar(start, goal, self.cfg.size, self.passable_known)

    def path_len(self, start, goal) -> int | None:
        p = self.plan_path(start, goal)
        return None if p is None else len(p)

    def visible_cells(self, d: Drone):
        r = self.cfg.view_radius
        x0, y0 = d.pos
        for y in range(y0 - r, y0 + r + 1):
            for x in range(x0 - r, x0 + r + 1):
                if self.in_bounds((x, y)) and abs(x - x0) + abs(y - y0) <= r + 1:
                    yield (x, y)

    def explored_fraction(self) -> float:
        n = self.cfg.size
        known = sum(1 for y in range(n) for x in range(n) if self.known[y][x] != Cell.UNKNOWN)
        return known / (n * n)

    def all_found(self) -> bool:
        return all(v.found for v in self.victims)

    def done(self) -> bool:
        no_drones = not any(d.alive for d in self.drones)
        return self.all_found() or no_drones or self.step_count >= self.cfg.max_steps

    def _emit(self, kind: str, drone_id: int | None, detail: str = "") -> None:
        ev = Event(kind, drone_id, self.step_count, detail)
        self.events.append(ev)
        self.log.append(ev)

    def pop_events(self) -> list[Event]:
        evs, self.events = self.events, []
        return evs

    # -------------------------------------------------------------- commands (called after the safety check)

    def set_target(self, drone_id: int, target: tuple[int, int], note: str = "") -> bool:
        d = self.drones[drone_id]
        d.note = note
        if target == d.pos:
            d.target, d.path = None, []
            d.mode = "charging" if d.pos == self.base and d.battery < self.cfg.battery_max else (
                "holding" if d.pos == self.base else "idle")
            return True
        path = self.plan_path(d.pos, target)
        if path is None:
            return False
        d.target, d.path = target, path[1:]
        d.mode = "returning" if target == self.base else "moving"
        return True

    def hold(self, drone_id: int, note: str = "") -> None:
        """Nothing useful to do: park at base (and recharge on the way in)."""
        d = self.drones[drone_id]
        if d.pos == self.base:
            d.target, d.path, d.note = None, [], note
            d.mode = "charging" if d.battery < self.cfg.battery_max else "holding"
        elif not self.set_target(drone_id, self.base, note):
            # no known way home (fire closed it): the drone is trapped and hovers where it is
            d.target, d.path, d.mode, d.note = None, [], "trapped", "trapped: fire cut the way home"

    # -------------------------------------------------------------- one tick

    def step(self) -> None:
        self.step_count += 1
        broken = self.breakdowns.get(self.step_count)
        if broken is not None and self.drones[broken].alive:
            self._lose(self.drones[broken], "breakdown (motor failure)")
        for d in self.drones:
            if d.alive:
                self._move_drone(d)
        if self.step_count % self.cfg.fire_spread_every == 0:
            self._spread_fire()
        for d in self.drones:
            if d.alive:
                self._check_drone(d)
        self._reveal_all()

    def _move_drone(self, d: Drone) -> None:
        if d.mode == "charging":
            d.battery = min(self.cfg.battery_max, d.battery + self.cfg.recharge_per_step)
            if d.battery >= self.cfg.battery_max:
                d.mode = "idle"
                self._low_battery_warned.discard(d.id)
                self._emit("charged", d.id, "battery full, ready")
            return
        if not d.path and d.mode == "returning" and d.pos != self.base:
            path = self.plan_path(d.pos, self.base)  # route home was cleared: plan it again
            d.path = path[1:] if path else []
        if not d.path:
            if d.pos != self.base:
                d.battery -= self.cfg.battery_per_idle
            return
        nxt = d.path[0]
        if self.cell(nxt) in (Cell.BUILDING, Cell.FIRE):
            # the plan went through something we did not know about
            d.path = []
            self._emit("path_blocked", d.id, f"blocked at {nxt} by {self.cell(nxt).name.lower()}")
            d.mode = "idle"
            return
        d.path.pop(0)
        d.pos = nxt
        d.battery -= self.cfg.battery_per_move
        if not d.path:
            if d.pos == self.base:
                d.mode = "charging"
                d.target = None
            else:
                d.mode = "idle"
                self._emit("target_reached", d.id, f"reached {d.pos}")
                d.target = None

    def _spread_fire(self) -> None:
        n = self.cfg.size
        new_fire = []
        for y in range(n):
            for x in range(n):
                if self.grid[y][x] != Cell.FIRE:
                    continue
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p = (x + dx, y + dy)
                    if self.in_bounds(p) and self.grid[p[1]][p[0]] == Cell.EMPTY:
                        if self.rng.random() < self.cfg.fire_spread_prob:
                            new_fire.append(p)
        protected = {v.pos for v in self.victims}            # victims shelter; fire does not take their cell
        protected |= {d.pos for d in self.drones if d.alive}  # airborne drones fly off a cell as it ignites
        bx, by = self.base
        for x, y in new_fire:
            if (x, y) in protected or abs(x - bx) + abs(y - by) <= 2:  # firefighters hold the base area
                continue
            self.grid[y][x] = Cell.FIRE

    def _check_drone(self, d: Drone) -> None:
        if self.cell(d.pos) == Cell.FIRE:
            self._lose(d, "flew into fire")
            return
        if d.battery <= 0:
            self._lose(d, "battery empty")
            return
        if d.battery < self.LOW_BATTERY and d.id not in self._low_battery_warned and d.mode != "returning":
            self._low_battery_warned.add(d.id)
            self._emit("low_battery", d.id, f"battery {d.battery:.0f}%")
        # fire close by?
        x0, y0 = d.pos
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                p = (x0 + dx, y0 + dy)
                if (dx or dy) and self.in_bounds(p) and self.cell(p) == Cell.FIRE and d.path:
                    if d.mode == "returning":  # on the way home: just take another route home
                        path = self.plan_path(d.pos, self.base)
                        d.path = path[1:] if path else d.path
                        return
                    if any(self.cell(q) == Cell.FIRE or abs(q[0] - p[0]) + abs(q[1] - p[1]) <= 1 for q in d.path[:2]):
                        self._emit("fire_near", d.id, f"fire at {p}")
                        d.path = []
                        d.mode = "idle"
                        return
        # victims in view
        visible = set(self.visible_cells(d))
        for v in self.victims:
            if not v.found and v.pos in visible:
                v.found, v.found_step, v.found_by = True, self.step_count, d.id
                self._emit("victim_found", d.id, f"victim {v.id} at {v.pos}")

    def _lose(self, d: Drone, reason: str) -> None:
        d.alive, d.mode, d.path, d.target, d.lost_reason = False, "lost", [], None, reason
        self._emit("drone_lost", d.id, reason)

    def _reveal_all(self) -> None:
        for d in self.drones:
            if d.alive:
                for x, y in self.visible_cells(d):
                    self.known[y][x] = self.grid[y][x]

    # -------------------------------------------------------------- views for agents

    def drone_view(self, d: Drone) -> dict:
        """What one drone knows: its own state plus its local surroundings."""
        fire_near = [p for p in self.visible_cells(d) if self.cell(p) == Cell.FIRE]
        return {
            "id": d.id,
            "pos": d.pos,
            "battery": round(d.battery, 1),
            "mode": d.mode,
            "area": d.area,
            "fire_in_view": fire_near[:8],
            "dist_to_base": self.path_len(d.pos, self.base),
        }

    def metrics(self) -> dict:
        found = [v for v in self.victims if v.found]
        return {
            "steps": self.step_count,
            "victims_found": len(found),
            "victims_total": len(self.victims),
            "all_found": self.all_found(),
            "time_to_all_found": max((v.found_step for v in found), default=None) if self.all_found() else None,
            "drones_lost": sum(1 for d in self.drones if not d.alive),
            "explored": round(self.explored_fraction(), 3),
        }
