# Drone Rescue Team – a Multi-Agent System

A team of autonomous drones searches a disaster area for victims. Each drone is an AI agent that
decides for itself based on what it can see, a commander crew coordinates the team, and a safety
agent checks every decision before it is carried out. During the mission one drone breaks down,
the fire keeps spreading, and the team has to adapt.

Final project for the Agentic AI course.

## The mission

- A 30×30 disaster area with buildings, spreading fire, and a charging base in the middle.
- 4 drones and 10 victims, grouped in two areas. Each drone sees only a few cells around it.
- One drone breaks down early in the mission (between steps 15 and 50).
- The mission ends when all victims are found, or when nothing reachable is left to search.

The same seed always gives the same map, victims, fire and breakdown.

## How it works

```
Simulation --event--> Drone agents (OpenAI Agents SDK, in parallel) --> Commander crew (CrewAI) --> Safety --> Simulation
     |                        |                                              |
     +------ MCP server <-----+------ the agents read the world through MCP -+
```

| Component | File | Course topic |
| --- | --- | --- |
| Simulation: map, buildings, spreading fire, battery, victims. Movement by A*, no AI | `rescue/sim/world.py` | – |
| MCP server that exposes the simulation: `map_overview`, `recent_reports`, `drone_status`, `list_candidates`, `check_target` | `rescue/mcp_server.py` | MCP |
| Drone agent, one per drone. Sees only its surroundings, can ask the MCP server, returns a structured decision | `rescue/agents/drone_agent.py` | OpenAI Agents SDK, Structured Outputs, Output Guardrail |
| Commander crew: a Situation Analyst reads the map through MCP, a Mission Planner assigns sectors | `rescue/agents/commander.py` | CrewAI, MCP, `output_pydantic` |
| Safety agent: fixed rules (no flying into fire, keep battery for the way home, no two drones to the same target). Runs as each drone's Output Guardrail, again before execution, and forces a drone home when its battery is about to run out | `rescue/agents/safety.py` | Guardrails |
| Orchestrator: the model is called only when something happens; drones decide in parallel | `rescue/orchestrator.py` | asyncio, orchestration |

The safety agent uses fixed rules rather than an LLM on purpose: a safety rule must give the same
answer every time and must be testable.

If an agent cannot decide (the model does not answer, returns invalid JSON, or the guardrail blocks it
twice), it falls back to a rule in the code and the mission continues.

## Quick start

You need [uv](https://docs.astral.sh/uv/), as in the course labs. The project uses Python 3.12 (like Lab 9);
uv installs it if it is missing.

```powershell
uv sync
copy .env.example .env        # Linux / macOS: cp .env.example .env
uv run python main.py         # live map
```

Keys in the window: `SPACE` pause / resume, `+` / `-` speed, `ESC` quit.

## Choosing a model

Choose the model in `.env`. No code changes are needed.

| Mode | When to use it | Cost |
| --- | --- | --- |
| `mock` | Development and tests. No model; agents use the rule in the code | Free, instant |
| `ollama` on your computer | Testing with a real model at home | Free, slower |
| `ollama` on the Spark server | Final runs in the lab | Free |
| `openrouter` | A short test in the cloud, as in Lab 1 | `:free` models cost nothing but allow about 50 requests a day |

**Ollama at home:** install from https://ollama.com, run `ollama pull qwen2.5:7b`, and set in `.env`:

```
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
```

**In the lab:** set `OLLAMA_BASE_URL` in `.env` to the Spark server's address and `LLM_MODEL` to a model available there.

## Useful commands

```powershell
uv run python main.py --verbose                 # full log of every decision
uv run python main.py --provider mock           # no model
uv run python main.py --seed 4                  # another map
uv run python main.py --no-view --verbose       # text only, no window
uv run python check_setup.py                    # check each component and time it
uv run pytest -q                                # tests
```

At the end of a mission the terminal shows how long it took and how much of that was spent waiting for the agents.

## Faster runs on a laptop

A local model running on a CPU without a graphics card is slow. On a laptop with 16 GB of RAM and
`qwen2.5:7b`, a drone decision takes about 20 seconds and a commander plan about 2.5 minutes.
These settings go in `.env`:

| Setting | What it does |
| --- | --- |
| `DRONE_TOOLS=off` | The drone does not call the MCP check before choosing: one model call instead of two. The guardrail still checks every decision |
| `COMMANDER=rule` | The commander plans by rule, to test only the drone agents |
| `DRONES=rule` | The drones decide by rule, to test only the commander crew |
| `CANDIDATES=3` | How many targets a drone is offered per decision |
| `DRONE_TIMEOUT`, `COMMANDER_TIMEOUT` | Seconds before an agent falls back to the rule (default 120 and 300) |
| `CREW_VERBOSE=1` | Watch the commander crew think |

## Tests

`uv run pytest -q` also runs a full mission against a **fake model** (`tests/fake_model_server.py`)
that behaves like an OpenAI-compatible server. This checks the whole real path (Agents SDK, CrewAI,
MCP tool calls and the guardrail) without Ollama or the lab.


## Phoenix tracing (optional)

```powershell
uv sync --group tracing
```

Then add `PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006` (or the address used in the labs) to `.env`.

## Project structure

```
main.py                  run a mission
check_setup.py           check each component, step by step
rescue/llm.py            model settings (mock / ollama / openrouter) for the SDK and for CrewAI
rescue/mcp_server.py     the simulation as an MCP server
rescue/orchestrator.py   the event loop
rescue/sim/              simulation, A* pathfinding, live map
rescue/agents/           drone agents, commander crew, safety, schemas, sectors
tests/                   tests, including a fake model server
```