"""Check the setup step by step, and time each step.

  uv run python check_setup.py

Run it when something hangs: the step it stops at is the problem.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request

from rescue.llm import LLM


def step(name):
    print(f"\n[{name}]", flush=True)
    return time.perf_counter()


def done(t0, extra=""):
    print(f"  OK  {time.perf_counter() - t0:.1f}s {extra}", flush=True)


async def main():
    llm = LLM()
    import os
    print(f"model from .env: {llm.describe()}")
    print(f"options: DRONE_TOOLS={os.getenv('DRONE_TOOLS', 'on')} COMMANDER={os.getenv('COMMANDER', 'crew')} "
          f"DRONES={os.getenv('DRONES', 'llm')} CANDIDATES={os.getenv('CANDIDATES', '3')}")
    if llm.is_mock:
        print("LLM_PROVIDER is mock: nothing to check. Set LLM_PROVIDER=ollama in .env first.")
        return

    if llm.provider == "ollama":
        t0 = step("1. Is Ollama running?")
        try:
            with urllib.request.urlopen(llm.base_url + "/api/tags", timeout=10) as r:
                names = [m["name"] for m in json.load(r)["models"]]
        except Exception as e:
            print(f"  FAIL  cannot reach Ollama at {llm.base_url}: {e}\n  Open the Ollama app, then try again.")
            return
        done(t0, f"models installed: {names}")
        if not any(n == llm.model or n.split(':')[0] == llm.model for n in names):
            print(f"  FAIL  '{llm.model}' is not installed. Run:  ollama pull {llm.model}")
            return

    t0 = step("2. Does the model answer? (the first answer also loads it into memory)")
    from openai import AsyncOpenAI
    url = llm.base_url + "/v1" if llm.provider == "ollama" else llm.base_url
    client = AsyncOpenAI(base_url=url, api_key=llm.api_key, timeout=300)
    try:
        r = await client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content": "Say OK."}])
    except Exception as e:
        print(f"  FAIL  {type(e).__name__}: {e}")
        return
    done(t0, f"-> {r.choices[0].message.content!r}")
    t0 = step("3. Second answer (model already loaded: this is the real speed)")
    await client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content": "Say OK."}])
    done(t0)

    t0 = step("4. Start the simulation's MCP server and call a tool")
    from rescue import mcp_server
    from rescue.orchestrator import Mission
    from rescue.sim.world import World, WorldConfig
    mission = Mission(World(WorldConfig(n_drones=2)), llm)
    await mission.sdk_mcp.connect()
    tools = [t.name for t in await mission.sdk_mcp.list_tools()]
    done(t0, f"tools: {tools}  ({mcp_server.URL})")

    try:
        t0 = step("5. Commander crew (CrewAI): one plan  (can take a few minutes on a laptop; "
                  "set CREW_VERBOSE=1 in .env to watch it)")
        plan = await mission.commander.plan("start", [0, 1])
        ok = mission.commander.used_fallback == 0
        done(t0, f"-> {plan.summary}" + ("" if ok else "   (the crew FAILED and the rule was used)"))

        t0 = step("6. One drone agent (OpenAI Agents SDK): one decision")
        decision, _ = await mission.drones[0].decide("check")
        ok = mission.drones[0].used_fallback == 0
        done(t0, f"-> {decision.action} {decision.candidate}: {decision.reason}" +
             ("" if ok else "   (the agent FAILED and the rule was used)"))
    finally:
        await mission.sdk_mcp.cleanup()

    print("\nAll steps finished. A full mission makes many such calls; multiply step 6 by about 40-80.")


if __name__ == "__main__":
    asyncio.run(main())
