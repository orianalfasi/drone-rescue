"""Drone agent (OpenAI Agents SDK): one per drone. Knows only what its drone sees and its own sector.

- Structured output: the SDK returns a validated DroneDecision (output_type), as in Lab 6.
- Tools: it can call the simulation's MCP server (drone_status, list_candidates, check_target).
- Output guardrail: before the decision leaves the agent, the safety system checks it (Lab 6).
  If the guardrail trips, the agent is asked again with the reason.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

from ..llm import LLM
from ..sim.world import World
from .safety import SafetyAgent
from .schemas import DroneDecision
from .sectors import candidate_targets

DRONE_TIMEOUT = float(os.getenv("DRONE_TIMEOUT", "120"))  # seconds per decision before the rule takes over
# DRONE_TOOLS=off: the drone does not call the MCP check before choosing (one model call instead of two).
# The safety guardrail still checks every choice. Faster on a laptop; keep "on" to show MCP use by the drones.
N_CANDIDATES = int(os.getenv("CANDIDATES", "3"))  # options offered to the model per decision
DRONE_TOOLS = os.getenv("DRONE_TOOLS", "on").lower() != "off"
# DRONES=rule: drones use the rule, not the model (to test the commander crew alone)
DRONES_USE_MODEL = os.getenv("DRONES", "llm").lower() != "rule"

INSTRUCTIONS = """You are the onboard agent of search-and-rescue drone {id}.
You are part of a team of drones searching a disaster area for victims. A commander assigns you a sector.
You only know what is in the message (your state, your sector, and candidate targets that your navigation
computer calculated) and what your tools return. Choose what to do next.

Guidelines:
- Each candidate: i (index to answer with), target, path (moves), new_cells (cells it reveals),
  battery_needed (round trip), near_fire.
- Prefer targets that reveal many new cells and are close.
- Avoid targets near known fire unless nothing else is left.
- battery_needed must be below your battery.
{tool_line}- If my_sector_done is true, your sector is finished and the candidates are nearby areas no other drone covers:
  keep searching them, and tell the commander in message_to_commander.
- If there are no candidates at all, or you cannot search safely, set request_reassignment true.
- If the safety system blocked your previous choice, read its reason and choose differently.
Answer with the structured decision only. Keep reason to one short sentence.
"""

TOOL_LINE = "- If two candidates look equally good, you may call check_target to ask the safety system first.\n"


class DroneAgent:
    def __init__(self, drone_id: int, world: World, llm: LLM, safety: SafetyAgent, mcp_server=None):
        self.id = drone_id
        self.world = world
        self.llm = llm
        self.safety = safety
        self.used_fallback = 0
        self.sdk_agent = None
        if not llm.is_mock and DRONES_USE_MODEL:
            self.sdk_agent = self._build(mcp_server if DRONE_TOOLS else None)

    def _build(self, mcp_server):
        from agents import Agent, GuardrailFunctionOutput, ModelSettings, output_guardrail

        safety, me = self.safety, self.id

        @output_guardrail
        async def safety_guardrail(ctx, agent, output: DroneDecision) -> GuardrailFunctionOutput:
            cands = ctx.context["candidates"]
            if output.action != "explore":
                return GuardrailFunctionOutput(output_info="ok", tripwire_triggered=False)
            if output.candidate is None or not 0 <= output.candidate < len(cands):
                return GuardrailFunctionOutput(output_info=f"candidate {output.candidate} does not exist",
                                               tripwire_triggered=True)
            verdict = safety.check_target(me, tuple(cands[output.candidate]["target"]))
            return GuardrailFunctionOutput(output_info=verdict.reason or "ok", tripwire_triggered=not verdict.ok)

        return Agent(
            name=f"drone-{self.id}",
            instructions=INSTRUCTIONS.format(id=self.id, tool_line=TOOL_LINE if mcp_server else ""),
            model=self.llm.sdk_model(),
            model_settings=ModelSettings(temperature=0.2),
            output_type=DroneDecision,
            output_guardrails=[safety_guardrail],
            mcp_servers=[mcp_server] if mcp_server else [],
        )

    def context(self, trigger: str, blocked_reason: str | None = None) -> dict:
        d = self.world.drones[self.id]
        cands = candidate_targets(self.world, d.pos, d.area, k=N_CANDIDATES)
        sector_done = d.area is not None and not cands
        if sector_done:
            # my sector is finished: keep searching nearby on my own, away from the other drones' sectors
            others = [o.area for o in self.world.drones if o.id != self.id and o.alive and o.area]
            cands = candidate_targets(self.world, d.pos, None, k=N_CANDIDATES, exclude=others)
            for c in cands:
                c["outside_my_sector"] = True
        for c in cands:
            c["battery_needed_round_trip"] = round(self.safety.battery_needed(c["path_length"], c["return_length"]), 1)
        return {
            "trigger": trigger,
            "me": self.world.drone_view(d),
            "candidates": cands,
            "previous_choice_blocked_by_safety": blocked_reason,
            "my_sector_done": sector_done,
        }

    @staticmethod
    def message(ctx: dict) -> str:
        """Compact JSON for the model: fewer tokens = faster answers on a laptop."""
        me = {k: v for k, v in ctx["me"].items() if v not in (None, [], "")}
        if "fire_in_view" in me:
            me["fire_in_view"] = len(me["fire_in_view"])
        short = {"trigger": ctx["trigger"], "me": me,
                 "candidates": [{"i": c["index"], "target": c["target"], "path": c["path_length"],
                                 "new_cells": c["new_cells_expected"], "battery_needed": c["battery_needed_round_trip"],
                                 "near_fire": c["near_known_fire"]} for c in ctx["candidates"]]}
        if ctx.get("my_sector_done"):
            short["my_sector_done"] = True  # candidates are outside my sector, away from the other drones
        if ctx.get("previous_choice_blocked_by_safety"):
            short["blocked_by_safety"] = ctx["previous_choice_blocked_by_safety"]
        return json.dumps(short, ensure_ascii=False, separators=(",", ":"), default=list)

    async def decide(self, trigger: str, blocked_reason: str | None = None) -> tuple[DroneDecision, dict]:
        ctx = self.context(trigger, blocked_reason)
        if self.sdk_agent is not None:
            from agents import OutputGuardrailTripwireTriggered, Runner

            for attempt in range(2):
                t0 = time.perf_counter()
                try:
                    msg = self.message(ctx)
                    result = await asyncio.wait_for(
                        Runner.run(self.sdk_agent, msg, context=ctx, max_turns=6), timeout=DRONE_TIMEOUT)
                    self.llm.stats.count(f"drone-{self.id}", time.perf_counter() - t0)
                    return result.final_output, ctx
                except OutputGuardrailTripwireTriggered as e:
                    self.llm.stats.count(f"drone-{self.id}", time.perf_counter() - t0)
                    ctx["previous_choice_blocked_by_safety"] = str(e.guardrail_result.output.output_info)
                except Exception as e:  # model down, too slow, bad JSON, too many turns...
                    self.llm.stats.count(f"drone-{self.id}", time.perf_counter() - t0, failed=True)
                    why = "timed out" if isinstance(e, (asyncio.TimeoutError, TimeoutError)) else type(e).__name__
                    print(f"  ! drone {self.id} agent failed ({why}); using the rule", flush=True)
                    break
        self.used_fallback += 1
        return self.fallback(ctx), ctx

    def fallback(self, ctx: dict) -> DroneDecision:
        """The rule the drone uses with LLM_PROVIDER=mock, or when the model fails."""
        me, cands = ctx["me"], ctx["candidates"]
        blocked = ctx["previous_choice_blocked_by_safety"]
        affordable = [c for c in cands if c["battery_needed_round_trip"] <= me["battery"]]
        safe = [c for c in affordable if not c["near_known_fire"]] or affordable
        if blocked:
            safe = safe[1:] or safe
        if safe:
            best = max(safe, key=lambda c: c["new_cells_expected"] / (c["path_length"] + 3))
            if ctx.get("my_sector_done"):
                return DroneDecision(action="explore", candidate=best["index"], reason="sector done, searching nearby",
                                     message_to_commander="my sector is done; searching nearby uncovered areas")
            return DroneDecision(action="explore", candidate=best["index"], reason="best gain per distance")
        if cands and not affordable:
            if me["battery"] >= 95:  # full battery and still too far: the sector is out of range
                return DroneDecision(action="hold", reason="sector out of range", request_reassignment=True,
                                     message_to_commander="my sector is too far for a round trip")
            return DroneDecision(action="return_to_base", reason="not enough battery for any target")
        return DroneDecision(action="hold", reason="sector finished", request_reassignment=True,
                             message_to_commander="my sector is explored")
