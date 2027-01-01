"""The main loop: the simulation ticks; agents are called only when events happen.

Each round: the commander crew plans sectors when the team needs it, the drone agents that need a
decision think in parallel, and every decision passes the safety guardrail before the simulation runs it.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Callable

from .agents.commander import CommanderAgent
from .agents.drone_agent import DroneAgent
from .agents.safety import SafetyAgent
from .agents.sectors import make_sectors
from .llm import LLM
from .sim.world import World

DRONE_TRIGGERS = {"target_reached", "low_battery", "path_blocked", "fire_near", "charged", "start"}
COMMANDER_TRIGGERS = {"start", "drone_lost", "charged"}
# The commander replans the whole team every REPLAN_EVERY steps. In tests, replanning only on events
# (or every 100-150 steps) left drones idle and missions took about twice as long.
REPLAN_EVERY = int(os.getenv("REPLAN_EVERY", "50"))


@dataclass
class RunResult:
    seed: int
    metrics: dict
    llm_calls: int
    llm_failures: int
    llm_seconds: float
    fallback_decisions: int
    safety_blocked: int
    safety_forced_returns: int
    wall_seconds: float = 0.0          # the whole mission, start to end
    waiting_seconds: float = 0.0       # of that, time the simulation waited for agents to decide
    per_agent: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


class Mission:
    def __init__(self, world: World, llm: LLM, verbose: bool = False):
        self.world, self.llm, self.verbose = world, llm, verbose
        self.safety = SafetyAgent(world)
        self.sectors = make_sectors(world.cfg.size)
        self.sdk_mcp = None
        mcp_url = None
        if not llm.is_mock:
            # the simulation becomes an MCP server; the agents reach it through MCP clients
            from agents.mcp import MCPServerStreamableHttp, create_static_tool_filter

            from . import mcp_server

            mcp_url = mcp_server.start_in_background()
            mcp_server.STATE["mission"] = self
            self.sdk_mcp = MCPServerStreamableHttp(
                params={"url": mcp_url}, name="drone-rescue-sim", cache_tools_list=True,
                client_session_timeout_seconds=30,
                tool_filter=create_static_tool_filter(allowed_tool_names=["check_target"]),
            )
        self.commander = CommanderAgent(world, llm, self.sectors, mcp_url)
        self.drones = [DroneAgent(d.id, world, llm, self.safety, self.sdk_mcp) for d in world.drones]
        self.text_log: list[str] = []
        self.waiting_seconds = 0.0
        self.started_at: float | None = None
        self.thinking: str = ""          # what the agents are working on right now (shown in the window)
        self.stop_requested = False

    def elapsed(self) -> float:
        return 0.0 if self.started_at is None else time.perf_counter() - self.started_at

    def status(self, text: str) -> None:
        """Tell the person what the agents are doing while a slow model thinks."""
        self.thinking = text
        if text and not self.llm.is_mock:
            print(f"  ... {text}", flush=True)

    def say(self, line: str) -> None:
        self.text_log.append(line)
        if self.verbose:
            print(line)

    # ------------------------------------------------------------------ one decision round

    async def handle(self, events) -> None:
        w = self.world
        for ev in events:
            self.say(str(ev))
        kinds = {e.kind for e in events}
        need = {e.drone_id for e in events if e.kind in DRONE_TRIGGERS and e.drone_id is not None}
        if "start" in kinds:
            need |= {d.id for d in w.drones}
        # idle drones with nothing to do also need a decision
        need |= {d.id for d in w.drones if d.alive and d.mode == "idle" and not d.path}
        need = {i for i in need if w.drones[i].alive and w.drones[i].mode not in ("charging", "returning")}

        # the commander crew plans when the team changed, every REPLAN_EVERY steps, or for a drone with no sector
        to_assign = set()
        if kinds & COMMANDER_TRIGGERS or (w.step_count and w.step_count % REPLAN_EVERY == 0):
            to_assign = {d.id for d in w.drones if d.alive}
        to_assign |= {i for i in need if w.drones[i].area is None}
        to_assign = {i for i in to_assign if w.drones[i].mode != "trapped"}
        if to_assign:
            trigger = ", ".join(sorted(kinds & COMMANDER_TRIGGERS)) or "periodic replan"
            self.status(f"commander crew planning ({trigger})")
            plan = await self.commander.plan(trigger, sorted(to_assign))
            self.say(f"       COMMANDER: {plan.summary}")
            for a in plan.assignments:
                d = w.drones[a.drone_id]
                if d.mode == "moving" and not (d.target and self._in_area(d.target, d.area)):
                    d.path, d.target, d.mode = [], None, "idle"  # new sector: drop the old route
                if d.mode in ("idle", "holding"):
                    need.add(a.drone_id)
            need = {i for i in need if w.drones[i].alive and w.drones[i].mode not in ("charging", "returning")}

        # all drones that need a decision think in parallel (asyncio.gather, as in Lab 4)
        ids = sorted(need)
        trigger_of = {e.drone_id: e.kind for e in events if e.drone_id is not None}
        if ids:
            self.status(f"drone agents deciding: {', '.join(map(str, ids))}")
        results = await asyncio.gather(*(self.drones[i].decide(trigger_of.get(i, "idle")) for i in ids))
        reassign = []
        for i, (decision, ctx) in zip(ids, results):
            if (ctx.get("my_sector_done") or (decision.request_reassignment and not ctx["candidates"])) \
                    and w.drones[i].area:
                self.commander.mark_exhausted(w.drones[i].area)
            ok = await self._apply(i, decision, ctx)
            if decision.message_to_commander:
                self.commander.report(i, decision.message_to_commander)
            # a drone flying home to recharge needs no new sector now: it gets one when it is charged
            going_home = decision.action == "return_to_base" or (
                not ok and w.drones[i].mode in ("returning", "charging") and w.drones[i].battery < 50)
            if (decision.request_reassignment or not ok) and not going_home:
                reassign.append(i)
        if reassign:
            self.status("commander crew reassigning sectors")
            plan = await self.commander.plan("reassignment requested", reassign)
            self.say(f"       COMMANDER: {plan.summary}")
            for i in {a.drone_id for a in plan.assignments}:
                decision, ctx = await self.drones[i].decide("new sector")
                await self._apply(i, decision, ctx)
        self.status("")

    @staticmethod
    def _in_area(p, area) -> bool:
        return area is not None and area[0] <= p[0] <= area[2] and area[1] <= p[1] <= area[3]

    async def _apply(self, i: int, decision, ctx, retry: bool = True) -> bool:
        w = self.world
        if decision.action == "return_to_base":
            if not w.set_target(i, w.base, decision.reason):
                # fire has cut the way home: hover in place instead of asking again every step
                w.hold(i, "cut off from base by fire")
                self.say(f"       drone {i}: trapped, fire cut the way home")
                return False
            self.say(f"       drone {i}: return to base ({decision.reason})")
            return True
        if decision.action == "hold" or not ctx["candidates"]:
            w.hold(i, decision.reason)
            return False
        target = tuple(ctx["candidates"][decision.candidate]["target"])
        verdict = self.safety.check_target(i, target)
        if verdict.ok and w.set_target(i, target, decision.reason):
            self.say(f"       drone {i}: -> {target} ({decision.reason})")
            return True
        self.say(f"       SAFETY blocked drone {i} -> {target}: {verdict.reason}")
        if retry:  # the agent gets the reason and one more try
            decision2, ctx2 = await self.drones[i].decide("blocked", blocked_reason=verdict.reason)
            return await self._apply(i, decision2, ctx2, retry=False)
        w.set_target(i, w.base, "safety: no safe option, going home")
        return False

    # ------------------------------------------------------------------ run

    async def run(self, on_step: Callable[["Mission"], bool] | None = None) -> RunResult:
        heartbeat = None
        idle = getattr(on_step, "idle", None)
        if idle:  # keep the window alive and up to date while the agents think
            async def beat():
                while True:
                    if not idle(self):
                        self.stop_requested = True
                    await asyncio.sleep(0.1)
            heartbeat = asyncio.create_task(beat())
        try:
            if self.sdk_mcp is not None:  # after the heartbeat, so the window stays alive while connecting
                self.status("connecting to the simulation's MCP server")
                await self.sdk_mcp.connect()
            return await self._run(on_step)
        finally:
            if heartbeat:
                heartbeat.cancel()
            if self.sdk_mcp is not None:
                await self.sdk_mcp.cleanup()

    async def _run(self, on_step) -> RunResult:
        w = self.world
        self.started_at = time.perf_counter()
        parked_since = None
        while not w.done() and not self.stop_requested:
            # end early when every drone is parked and nothing reachable is left to search
            parked = all(d.mode in ("holding", "trapped") for d in w.drones if d.alive)
            parked_since = (parked_since if parked_since is not None else w.step_count) if parked else None
            if parked_since is not None and w.step_count - parked_since > 2 * REPLAN_EVERY:
                self.say(f"[{w.step_count:>4}] mission ended: nothing reachable left to search")
                break
            events = w.pop_events()
            if events or w.step_count % REPLAN_EVERY == 0 or any(
                d.alive and d.mode == "idle" and not d.path for d in w.drones
            ):
                t0 = time.perf_counter()
                await self.handle(events)
                self.waiting_seconds += time.perf_counter() - t0
            for d in w.drones:  # the guardrail watchdog runs every step
                if self.safety.must_return(d.id):
                    self.safety.force_return(d.id)
                    self.say(f"       SAFETY forced drone {d.id} home (battery {d.battery:.0f}%)")
            w.step()
            if on_step and not on_step(self):
                break
        for ev in w.pop_events():
            self.say(str(ev))
        return RunResult(
            seed=w.cfg.seed,
            metrics=w.metrics(),
            llm_calls=self.llm.stats.calls,
            llm_failures=self.llm.stats.failures,
            llm_seconds=round(self.llm.stats.seconds, 1),
            fallback_decisions=sum(a.used_fallback for a in self.drones) + self.commander.used_fallback,
            safety_blocked=self.safety.blocked,
            safety_forced_returns=self.safety.forced_returns,
            wall_seconds=round(time.perf_counter() - self.started_at, 1),
            waiting_seconds=round(self.waiting_seconds, 1),
            per_agent=self.llm.stats.summary(),
            log=self.text_log,
        )
