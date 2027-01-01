"""Quick checks: uv run pytest -q"""

import asyncio
import types

from rescue.agents.safety import SafetyAgent
from rescue.agents.schemas import DroneDecision
from rescue.llm import LLM
from rescue.orchestrator import Mission
from rescue.sim.pathfinding import astar
from rescue.sim.world import Cell, World, WorldConfig


def test_astar_goes_around_a_wall():
    wall = {(2, y) for y in range(0, 4)}
    path = astar((0, 0), (4, 0), 5, lambda p: p not in wall)
    assert path[0] == (0, 0) and path[-1] == (4, 0)
    assert not wall & set(path)


def test_world_is_reproducible():
    a, b = World(WorldConfig(seed=3)), World(WorldConfig(seed=3))
    assert a.grid == b.grid and [v.pos for v in a.victims] == [v.pos for v in b.victims]


def test_safety_blocks_trip_without_battery():
    w = World(WorldConfig(seed=1))
    safety = SafetyAgent(w)
    w.drones[0].battery = 5
    far = max(((x, y) for y in range(w.cfg.size) for x in range(w.cfg.size) if w.passable_known((x, y))),
              key=lambda p: abs(p[0] - w.base[0]) + abs(p[1] - w.base[1]))
    v = safety.check_target(0, far)
    assert not v.ok and v.rule == "battery"


def test_safety_blocks_known_fire():
    w = World(WorldConfig(seed=1))
    x, y = w.base[0] + 2, w.base[1]
    w.known[y][x] = Cell.FIRE
    assert SafetyAgent(w).check_target(0, (x, y)).rule == "no_go"


def test_mock_mission_finishes():
    for seed in (0, 1):
        r = asyncio.run(Mission(World(WorldConfig(seed=seed, max_steps=300)), LLM("mock")).run())
        assert r.metrics["steps"] <= 300
        assert r.metrics["victims_found"] > 0


# ---------------------------------------------------------------- the real path, with a fake model
# OpenAI Agents SDK (drones) + CrewAI (commander) + the MCP server, against tests/fake_model_server.py

import os

import pytest

from tests import fake_model_server


@pytest.fixture(scope="module")
def fake_model():
    url, server = fake_model_server.start()
    os.environ.update(LLM_BASE_URL=url, LLM_API_KEY="test", LLM_MODEL="fake-model")
    yield LLM
    server.shutdown()


def test_full_mission_with_sdk_crew_and_mcp(fake_model):
    fake_model_server.Handler.calls.clear()
    llm = fake_model("openai")
    m = Mission(World(WorldConfig(seed=2, max_steps=200)), llm)
    r = asyncio.run(m.run())
    calls = fake_model_server.Handler.calls
    assert r.llm_failures == 0 and r.fallback_decisions == 0      # every decision came from the agents
    assert llm.stats.by_agent.get("commander", 0) >= 1               # the CrewAI crew planned
    assert calls.count("analyst") >= 2                               # analyst: MCP tool call + brief
    assert calls.count("drone") > 2 * sum(k.startswith("drone") for k in llm.stats.by_agent)  # drones used MCP
    assert r.metrics["victims_found"] >= 6


def test_sdk_output_guardrail_blocks_unsafe_choice(fake_model):
    llm = fake_model("openai")
    w = World(WorldConfig(seed=1))
    m = Mission(w, llm)

    async def go():
        await m.sdk_mcp.connect()
        try:
            await m.commander.plan("start", [0])
            w.drones[0].battery = 6          # too little for any target
            return await m.drones[0].decide("test")
        finally:
            await m.sdk_mcp.cleanup()

    decision, ctx = asyncio.run(go())
    assert m.safety.blocked >= 2                  # the guardrail tripped on both tries
    assert m.drones[0].used_fallback == 1         # then the rule took over
    assert decision.action == "return_to_base"


def test_drone_going_home_is_not_reassigned():
    """A drone that returns to recharge must not trigger a commander plan (that made a slow loop)."""
    w = World(WorldConfig(seed=0))
    m = Mission(w, LLM("mock"))
    asyncio.run(m.commander.plan("start", [0, 1, 2, 3]))
    calls = []
    orig = m.commander.plan

    async def counting_plan(trigger, ids):
        calls.append(trigger)
        return await orig(trigger, ids)

    m.commander.plan = counting_plan

    async def going_home(trigger, blocked_reason=None):
        ctx = m.drones[0].context(trigger)
        return DroneDecision(action="return_to_base", reason="low battery", request_reassignment=True), ctx

    m.drones[0].decide = going_home
    w.drones[0].mode = "idle"
    w.drones[0].pos = (w.base[0] + 3, w.base[1])
    asyncio.run(m.handle([]))
    assert "reassignment requested" not in calls
    assert w.drones[0].mode == "returning"


def test_a_drone_breaks_down_during_the_mission():
    w = World(WorldConfig(seed=4))
    assert len(w.breakdowns) == 1
    step, drone = next(iter(w.breakdowns.items()))
    for _ in range(step):
        w.step()
    assert not w.drones[drone].alive and "breakdown" in w.drones[drone].lost_reason


def test_trapped_drone_is_not_asked_again():
    w = World(WorldConfig(seed=0))
    d = w.drones[0]
    d.pos = (w.base[0] + 4, w.base[1])
    for q in ((d.pos[0] + 1, d.pos[1]), (d.pos[0] - 1, d.pos[1]), (d.pos[0], d.pos[1] + 1), (d.pos[0], d.pos[1] - 1)):
        w.known[q[1]][q[0]] = Cell.FIRE  # fire all around
    w.hold(0, "test")
    assert d.mode == "trapped"
