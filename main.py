"""Run one mission.

  uv run python main.py                         # live map, model from .env (mock if not set)
  uv run python main.py --provider mock         # no model at all
  uv run python main.py --seed 4                # another map
  uv run python main.py --no-view --verbose     # text only
"""

from __future__ import annotations

import argparse
import asyncio

from rescue.llm import LLM
from rescue.orchestrator import Mission
from rescue.sim.world import World, WorldConfig


def parse():
    ap = argparse.ArgumentParser(description="Multi-agent drone rescue")
    ap.add_argument("--provider", choices=["mock", "ollama", "openrouter", "openai"], default=None,
                    help="overrides LLM_PROVIDER in .env")
    ap.add_argument("--model", default=None, help="overrides LLM_MODEL in .env")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--victims", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--no-view", action="store_true", help="run without the pygame window")
    ap.add_argument("--screenshot", default=None, help="save the final map to this PNG")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def fmt(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


async def main():
    a = parse()
    cfg = WorldConfig(n_drones=a.drones, n_victims=a.victims, max_steps=a.max_steps, seed=a.seed)
    world = World(cfg)
    llm = LLM(provider=a.provider, model=a.model)
    print(f"model: {llm.describe()} | drones: {a.drones} | seed: {a.seed}")
    mission = Mission(world, llm, verbose=a.verbose)
    if not llm.is_mock:
        print("With a local model the first decisions can take a minute or two (the model loads into memory).")

    viewer = None
    if not a.no_view or a.screenshot:
        from rescue.sim.render import Viewer
        viewer = Viewer(world, fps=a.fps, headless=a.no_view)
        viewer.draw(mission)  # show the map right away, before the first (slow) decisions
    result = await mission.run(on_step=viewer)
    if viewer and a.screenshot:
        viewer.draw(mission)
        viewer.save(a.screenshot)
        print(f"saved {a.screenshot}")

    print("\nresult:", result.metrics)
    print(f"LLM calls {result.llm_calls} (failed {result.llm_failures}), "
          f"rule fallbacks {result.fallback_decisions}, safety blocks {result.safety_blocked}, "
          f"forced returns {result.safety_forced_returns}")
    print(f"time: {fmt(result.wall_seconds)} in total, {fmt(result.waiting_seconds)} of it waiting for the agents")
    if not llm.is_mock:
        c, d = result.per_agent["commander"], result.per_agent["drone"]
        print(f"      commander crew: {c['runs']} plans, {c['avg_seconds']}s each | "
              f"drone agents: {d['runs']} decisions, {d['avg_seconds']}s each "
              f"(drones decide in parallel, so these add up to more than the waiting time)")
    if viewer and not a.no_view:
        print("Close the window to exit.")
        viewer.paused = True
        viewer(mission)  # keep the final picture on screen until closed or SPACE
        viewer.close()


if __name__ == "__main__":
    asyncio.run(main())
