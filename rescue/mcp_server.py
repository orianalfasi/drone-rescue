"""The simulation as an MCP server.

The agents do not reach into the simulation's Python objects. They read it, and check their plans,
through MCP tools, the same way the agents in Lab 9 used the weather and flight servers.
The server runs on localhost inside the same program, in a background thread.

Tools:
  map_overview      the shared map per sector + every drone's status (for the commander crew)
  recent_reports    what the drones reported to the commander
  drone_status      one drone's own state and surroundings
  list_candidates   the targets the drone's navigation computer calculated
  check_target      ask the safety system whether a target would be approved (dry run; used by the drones)

Run it on its own to look at it with an MCP client:  uv run python -m rescue.mcp_server
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time

from mcp.server.fastmcp import FastMCP

HOST = "127.0.0.1"
PORT = int(os.getenv("RESCUE_MCP_PORT", "8765"))
URL = f"http://{HOST}:{PORT}/mcp"

# The running mission. The orchestrator sets it; the tools only read it.
# The simulation waits while agents decide, so the state does not change under a tool call.
STATE: dict = {"mission": None}

mcp = FastMCP("drone-rescue-sim", host=HOST, port=PORT, log_level="WARNING")
# A client closing its connection makes the server log a harmless ClosedResourceError; keep the console clean.
logging.getLogger("mcp.server.streamable_http").setLevel(logging.CRITICAL)


def _mission():
    m = STATE["mission"]
    if m is None:
        raise RuntimeError("no mission is running")
    return m


@mcp.tool()
def map_overview() -> str:
    """The shared map per sector and every drone's status (only what drones have seen), as compact text."""
    m = _mission()
    from .agents.sectors import sector_summary

    w = m.world
    lines = [
        f"step {w.step_count}; victims found {sum(v.found for v in w.victims)}/{len(w.victims)}; "
        f"battery_per_move {w.cfg.battery_per_move}",
        "SECTORS: id | explored | known_fire_cells | victims_found | flight_from_base | nothing_reachable_left",
    ]
    for s in m.sectors:
        x = sector_summary(w, s)
        lines.append(f"{s.id} | {x['explored']:.0%} | {x['known_fire_cells']} | {x['victims_found_here']} | "
                     f"{x['flight_from_base']} | {'yes' if m.commander.is_exhausted(s.id) else 'no'}")
    lines.append("DRONES: id | alive | pos | battery | mode | current_sector")
    for d in w.drones:
        sec = next((s.id for s in m.sectors if d.area == s.bounds), None)
        lines.append(f"{d.id} | {'yes' if d.alive else 'no'} | {d.pos[0]},{d.pos[1]} | {round(d.battery)} | {d.mode} | {sec}")
    return "\n".join(lines)


@mcp.tool()
def recent_reports() -> list[str]:
    """The latest short reports the drones sent to the commander."""
    return _mission().commander.reports[-6:]


@mcp.tool()
def drone_status(drone_id: int) -> dict:
    """One drone's own state: position, battery, mode, assigned area, fire in view, distance home."""
    m = _mission()
    return m.world.drone_view(m.world.drones[drone_id])


@mcp.tool()
def list_candidates(drone_id: int) -> list[dict]:
    """Targets the drone's navigation computer calculated inside its sector, with path length,
    way back, expected new cells, nearby fire and the battery a round trip needs."""
    return _mission().drones[drone_id].context("tool")["candidates"]


@mcp.tool()
def check_target(drone_id: int, x: int, y: int) -> dict:
    """Dry run of the safety system: would flying this drone to (x, y) be approved? Returns ok, rule, reason."""
    v = _mission().safety.check_target(drone_id, (x, y), record=False)
    return {"ok": v.ok, "rule": v.rule, "reason": v.reason}


# ---------------------------------------------------------------- background server

_thread: threading.Thread | None = None


def _port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex((HOST, PORT)) == 0


def start_in_background(timeout: float = 10.0) -> str:
    """Start the MCP server once per program; return its URL."""
    global _thread
    if _thread is None:
        if _port_open():
            raise RuntimeError(f"port {PORT} is busy. Set RESCUE_MCP_PORT in .env to another port.")
        _thread = threading.Thread(target=lambda: mcp.run(transport="streamable-http"), daemon=True)
        _thread.start()
        t0 = time.time()
        while not _port_open():
            if time.time() - t0 > timeout:
                raise RuntimeError("the MCP server did not start")
            time.sleep(0.05)
    return URL


if __name__ == "__main__":
    # A demo world so the tools have something to show.
    import asyncio

    from .llm import LLM
    from .orchestrator import Mission
    from .sim.world import World, WorldConfig

    STATE["mission"] = Mission(World(WorldConfig()), LLM("mock"))
    asyncio.run(STATE["mission"].commander.plan("start", [0, 1, 2, 3]))
    print(f"MCP server on {URL}  (Ctrl+C to stop)")
    mcp.run(transport="streamable-http")
