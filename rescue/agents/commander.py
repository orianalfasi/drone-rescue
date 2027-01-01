"""Commander (CrewAI): a small crew that reads the shared map through MCP and assigns sectors.

  Situation Analyst  - calls the MCP tools map_overview and recent_reports, writes a short situation brief
  Mission Planner    - turns the brief into a CommanderPlan (structured output: output_pydantic)

The crew runs only when something big happens (mission start, a drone lost or recharged,
a drone asks for a new sector, or every 50 steps), so its slower, multi-step reasoning is affordable.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from ..llm import LLM
from ..sim.world import World
from .schemas import Assignment, CommanderPlan
from .sectors import Sector, sector_summary

COMMANDER_TIMEOUT = float(os.getenv("COMMANDER_TIMEOUT", "300"))  # seconds per plan before the rule takes over

ANALYST_TASK = """The commander needs a situation brief. Trigger: {trigger}.
Call map_overview to read the shared map and every drone's status, and recent_reports for the drones' reports.
Write a short brief: which sectors are least explored, which have fire or nothing reachable left,
where each drone is and how much battery it has, and what the drones reported."""

PLANNER_TASK = """Using the situation brief, assign each of these drones to ONE sector: {drones_to_assign}.
Sector ids are 0 to {last_sector}.
Rules:
- Spread the drones out: avoid two drones in the same sector unless it is large and unexplored.
- Prefer the least explored sectors. Sectors with much fire are risky.
- A drone with low battery gets a sector close to base. A sector is out of range when
  2.3 * flight_from_base * battery_per_move > 90.
- Never assign a sector marked nothing_reachable_left.
- If a drone asked to be reassigned, give it a different sector.
- If no sector is worth searching for a drone, leave it out: it stays parked at base.
- Only include the drones listed above."""


class CommanderAgent:
    def __init__(self, world: World, llm: LLM, sectors: list[Sector], mcp_url: str | None = None):
        self.world = world
        self.llm = llm
        self.sectors = sectors
        self.mcp_url = mcp_url
        self.reports: list[str] = []
        self.summaries: list[str] = []
        self.used_fallback = 0
        self.exhausted: dict[int, int] = {}  # sector id -> step when a drone found nothing reachable there
        # COMMANDER=rule: plan with the rule, not the crew (to test the drone agents alone)
        use_crew = os.getenv("COMMANDER", "crew").lower() != "rule"
        self.crew = self._build() if (not llm.is_mock and use_crew) else None

    EXHAUSTED_FOR = 60  # steps; the map changes (fire spreads), so look again later

    # ------------------------------------------------------------------ the crew

    def _build(self):
        os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
        from crewai import Agent, Crew, Process, Task
        from crewai.mcp import MCPServerHTTP
        from crewai.mcp.filters import create_static_tool_filter

        for name in ("crewai", "LiteLLM"):
            logging.getLogger(name).setLevel(logging.ERROR)
        model = self.llm.crew_llm()
        verbose = os.getenv("CREW_VERBOSE", "0") == "1"   # set CREW_VERBOSE=1 in .env to watch the crew think
        tools_server = MCPServerHTTP(
            url=self.mcp_url,
            tool_filter=create_static_tool_filter(allowed_tool_names=["map_overview", "recent_reports"]),
        )
        analyst = Agent(
            role="Situation Analyst",
            goal="Give the commander an accurate picture of the search from the shared map.",
            backstory="You read the drones' shared map through your tools. You report only what the tools return.",
            llm=model,
            mcps=[tools_server],
            allow_delegation=False,
            max_iter=4,              # small local models can loop; stop early and let the rule take over
            verbose=verbose,
        )
        planner = Agent(
            role="Mission Planner",
            goal="Assign drones to sectors so the team finds all victims fast and loses no drone.",
            backstory="You command a team of search-and-rescue drones. You plan from the analyst's brief.",
            llm=model,
            allow_delegation=False,
            max_iter=3,
            verbose=verbose,
        )
        brief = Task(description=ANALYST_TASK, expected_output="A short situation brief.", agent=analyst)
        plan = Task(description=PLANNER_TASK, expected_output="Sector assignments for the listed drones.",
                    agent=planner, context=[brief], output_pydantic=CommanderPlan)
        return Crew(agents=[analyst, planner], tasks=[brief, plan], process=Process.sequential, verbose=verbose)

    # ------------------------------------------------------------------ helpers used by tools and the rule

    def mark_exhausted(self, area) -> None:
        for s in self.sectors:
            if s.bounds == area:
                self.exhausted[s.id] = self.world.step_count

    def is_exhausted(self, sector_id: int) -> bool:
        t = self.exhausted.get(sector_id)
        return t is not None and self.world.step_count - t < self.EXHAUSTED_FOR

    def report(self, drone_id: int, text: str) -> None:
        self.reports.append(f"step {self.world.step_count}, drone {drone_id}: {text}")
        self.reports = self.reports[-12:]

    def context(self, to_assign: list[int]) -> dict:
        w = self.world
        return {
            "sectors": [sector_summary(w, s) | {"nothing_reachable_left": self.is_exhausted(s.id)}
                        for s in self.sectors],
            "drones": [{"id": d.id, "alive": d.alive, "current_sector":
                        next((s.id for s in self.sectors if d.area == s.bounds), None)} for d in w.drones],
            "drones_to_assign": to_assign,
        }

    # ------------------------------------------------------------------ plan

    async def plan(self, trigger: str, to_assign: list[int]) -> CommanderPlan:
        to_assign = [i for i in to_assign if self.world.drones[i].alive]
        if not to_assign:
            return CommanderPlan(assignments=[], summary="nothing to assign")
        ctx = self.context(to_assign)
        plan = None
        if self.crew is not None:
            t0 = time.perf_counter()
            try:
                inputs = {"trigger": trigger, "drones_to_assign": str(to_assign), "last_sector": len(self.sectors) - 1}
                result = await asyncio.wait_for(asyncio.to_thread(self.crew.kickoff, inputs=inputs),
                                                timeout=COMMANDER_TIMEOUT)
                plan = result.pydantic
                if not isinstance(plan, CommanderPlan):
                    raise ValueError("the crew did not return a plan")
                plan = self._clean(plan, ctx, to_assign)
                self.llm.stats.count("commander", time.perf_counter() - t0)
            except Exception as e:
                self.llm.stats.count("commander", time.perf_counter() - t0, failed=True)
                why = "timed out" if isinstance(e, (asyncio.TimeoutError, TimeoutError)) else f"{type(e).__name__}: {e}"[:160]
                print(f"  ! commander crew failed ({why}); using the rule", flush=True)
                plan = None
        if plan is None:
            self.used_fallback += 1
            plan = self.fallback(ctx, to_assign)
        for a in plan.assignments:
            self.world.drones[a.drone_id].area = self.sectors[a.sector_id].bounds
        self.summaries.append(f"[{self.world.step_count:>4}] {trigger}: {plan.summary}")
        return plan

    def _clean(self, plan: CommanderPlan, ctx: dict, to_assign: list[int]) -> CommanderPlan:
        """Keep only valid assignments; drones the model forgot get the rule."""
        blocked = {s["sector_id"] for s in ctx["sectors"] if s["nothing_reachable_left"]}
        valid = {s.id for s in self.sectors} - blocked
        plan.assignments = [a for a in plan.assignments if a.drone_id in to_assign and a.sector_id in valid]
        missing = set(to_assign) - {a.drone_id for a in plan.assignments}
        if missing:
            plan.assignments += self.fallback(ctx, sorted(missing)).assignments
        return plan

    def fallback(self, ctx: dict, to_assign: list[int]) -> CommanderPlan:
        """Rule-based plan: least-explored sectors first, low battery stays close, no doubling up."""
        sectors = {s["sector_id"]: s for s in ctx["sectors"]}
        taken = {d["current_sector"] for d in ctx["drones"]
                 if d["alive"] and d["id"] not in to_assign and d["current_sector"] is not None}
        assignments = []
        max_flight = (self.world.cfg.battery_max - 10) / (2.3 * self.world.cfg.battery_per_move)
        for drone_id in sorted(to_assign, key=lambda i: -self.world.drones[i].battery):
            d = self.world.drones[drone_id]
            current = next((x["current_sector"] for x in ctx["drones"] if x["id"] == drone_id), None)

            def score(s):
                cx, cy = self.sectors[s["sector_id"]].center
                penalty = 0.6 if s["sector_id"] in taken else 0.0
                penalty += (abs(cx - d.pos[0]) + abs(cy - d.pos[1])) / 80   # prefer sectors near the drone
                if s["sector_id"] == current and s["explored"] < 0.9:
                    penalty -= 0.25                                         # do not swap sectors for nothing
                penalty += 0.05 * s["known_fire_cells"]
                penalty += s["flight_from_base"] / (120 if d.battery >= 60 else 50)
                return (1 - s["explored"]) - penalty

            open_sectors = [s for s in sectors.values() if s["explored"] < 0.995 and not s["nothing_reachable_left"]
                            and s["flight_from_base"] is not None and s["flight_from_base"] <= max_flight]
            if not open_sectors:
                break
            best = max(open_sectors, key=score)
            taken.add(best["sector_id"])
            assignments.append(Assignment(drone_id=drone_id, sector_id=best["sector_id"],
                                          reason=f"least explored ({best['explored']:.0%})"))
        return CommanderPlan(assignments=assignments,
                             summary=", ".join(f"d{a.drone_id}->s{a.sector_id}" for a in assignments) or "no open sectors")
