"""Guardrails. Every command passes through here before the simulation runs it.

These checks are deterministic on purpose: a safety rule must give the same answer every time
and must be testable. The LLM agents decide; the guardrail can only approve or block.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..sim.world import Cell, World

SAFETY_MARGIN = 1.15   # keep 15% battery spare for detours
RESERVE = 4.0          # and a few extra moves


@dataclass
class Verdict:
    ok: bool
    rule: str = ""
    reason: str = ""


@dataclass
class SafetyAgent:
    world: World
    blocked: int = 0
    forced_returns: int = 0
    log: list[str] = field(default_factory=list)

    def battery_needed(self, path_len: int, return_len: int) -> float:
        per = self.world.cfg.battery_per_move
        return (path_len + return_len * SAFETY_MARGIN) * per + RESERVE

    def check_target(self, drone_id: int, target: tuple[int, int], record: bool = True) -> Verdict:
        self._record = record
        w, d = self.world, self.world.drones[drone_id]
        if not d.alive:
            return self._block(drone_id, "dead", "drone is lost")
        if not w.in_bounds(target):
            return self._block(drone_id, "bounds", f"target {target} is outside the map")
        if w.known_cell(target) in (Cell.BUILDING, Cell.FIRE):
            return self._block(drone_id, "no_go", f"target {target} is a known {w.known_cell(target).name.lower()}")
        path = w.plan_path(d.pos, target)
        if path is None:
            return self._block(drone_id, "no_path", f"no known safe path to {target}")
        if target != w.base:
            back = w.path_len(target, w.base)
            if back is None:
                return self._block(drone_id, "no_return", f"no way back to base from {target}")
            need = self.battery_needed(len(path) - 1, back - 1)
            if d.battery < need:
                return self._block(
                    drone_id, "battery", f"needs {need:.0f}% for the round trip, has {d.battery:.0f}%"
                )
            for other in w.drones:
                if other.id != drone_id and other.alive and other.target == target:
                    return self._block(drone_id, "collision", f"drone {other.id} is already flying to {target}")
        return Verdict(True)

    def must_return(self, drone_id: int) -> bool:
        """Watchdog that runs every step, even when no agent was asked anything."""
        w, d = self.world, self.world.drones[drone_id]
        if not d.alive or d.mode in ("returning", "charging") or d.pos == w.base:
            return False
        back = w.path_len(d.pos, w.base)
        if back is None:
            return False
        return d.battery <= (back - 1) * SAFETY_MARGIN + RESERVE

    def force_return(self, drone_id: int) -> None:
        self.forced_returns += 1
        self.log.append(f"[{self.world.step_count:>4}] FORCED RETURN drone {drone_id}: battery only covers the way home")
        self.world.set_target(drone_id, self.world.base, "safety: forced return")

    def _block(self, drone_id: int, rule: str, reason: str) -> Verdict:
        if not getattr(self, "_record", True):  # a dry run from the check_target tool
            return Verdict(False, rule, reason)
        self.blocked += 1
        self.log.append(f"[{self.world.step_count:>4}] BLOCKED drone {drone_id} ({rule}): {reason}")
        return Verdict(False, rule, reason)
