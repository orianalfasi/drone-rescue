"""One place that decides which model the agents talk to.

Set LLM_PROVIDER in .env:
  mock        - no model at all. Agents use their built-in rule (fallback). Works anywhere, instantly.
  ollama      - Ollama on your laptop (default http://localhost:11434) or on the lab's Spark server.
  openrouter  - a cloud model through OpenRouter, like Lab 1 (cloud). Needs OPENROUTER_API_KEY.
  openai      - any other OpenAI-compatible server (set LLM_BASE_URL and LLM_API_KEY).

The same settings feed both frameworks:
  sdk_model()  -> a model for the OpenAI Agents SDK (the drone agents), as in Labs 5-7
  crew_llm()   -> a model for CrewAI (the commander crew), as in Labs 8-9
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

DEFAULTS = {
    "ollama": ("http://localhost:11434", "ollama", "qwen2.5:3b"),
    "openrouter": ("https://openrouter.ai/api/v1", None, "openai/gpt-4o-mini"),
    "openai": ("https://api.openai.com/v1", None, "gpt-4o-mini"),
}


@dataclass
class LLMStats:
    calls: int = 0          # agent runs (one drone decision or one commander plan)
    failures: int = 0       # runs that failed and fell back to the rule
    seconds: float = 0.0
    by_agent: dict[str, int] = field(default_factory=dict)
    seconds_by_agent: dict[str, float] = field(default_factory=dict)

    def count(self, agent: str, seconds: float, failed: bool = False) -> None:
        self.calls += 1
        self.seconds += seconds
        self.failures += int(failed)
        self.by_agent[agent] = self.by_agent.get(agent, 0) + 1
        self.seconds_by_agent[agent] = self.seconds_by_agent.get(agent, 0.0) + seconds

    def summary(self) -> dict:
        """Commander vs drones: how many runs and the average seconds per run."""
        out = {}
        for group in ("commander", "drone"):
            runs = sum(n for a, n in self.by_agent.items() if a.startswith(group))
            secs = sum(t for a, t in self.seconds_by_agent.items() if a.startswith(group))
            out[group] = {"runs": runs, "avg_seconds": round(secs / runs, 1) if runs else 0.0}
        return out


class LLMError(RuntimeError):
    pass


_tracing_on = False


def init_tracing() -> bool:
    """Optional: send the agents' model calls to Phoenix, like the course labs.

    Install once:  uv sync --group tracing
    Then set PHOENIX_COLLECTOR_ENDPOINT in .env (for example http://localhost:6006).
    """
    global _tracing_on
    if _tracing_on or not os.getenv("PHOENIX_COLLECTOR_ENDPOINT"):
        return _tracing_on
    try:
        from openinference.instrumentation.openai import OpenAIInstrumentor
        from phoenix.otel import register

        provider = register(project_name=os.getenv("PHOENIX_PROJECT", "drone-rescue"))
        OpenAIInstrumentor().instrument(tracer_provider=provider)
        _tracing_on = True
    except ImportError:
        print("Phoenix tracing skipped: run `uv sync --group tracing` first")
    return _tracing_on


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
        self.stats = LLMStats()
        self.model = None
        self.base_url = None
        self.api_key = None
        if self.provider == "mock":
            return
        if self.provider not in DEFAULTS:
            raise ValueError(f"Unknown LLM_PROVIDER '{self.provider}'. Use mock, ollama, openrouter or openai.")
        base_url, key, default_model = DEFAULTS[self.provider]
        if self.provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", base_url).rstrip("/").removesuffix("/v1")
        elif self.provider == "openrouter":
            key = os.getenv("OPENROUTER_API_KEY")
            if not key:
                raise ValueError("Add OPENROUTER_API_KEY to .env (see .env.example)")
        else:
            base_url = os.getenv("LLM_BASE_URL", base_url)
            key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "none"
        self.base_url, self.api_key = base_url, key
        self.model = model or os.getenv("LLM_MODEL", default_model)
        init_tracing()

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"

    def describe(self) -> str:
        return "mock (rule-based, no model)" if self.is_mock else f"{self.provider} / {self.model}"

    # ------------------------------------------------------------ OpenAI Agents SDK

    def sdk_model(self):
        from agents import OpenAIChatCompletionsModel, set_tracing_disabled
        from openai import AsyncOpenAI

        set_tracing_disabled(True)  # no OpenAI trace upload; use Phoenix instead (see init_tracing)
        url = self.base_url + "/v1" if self.provider == "ollama" else self.base_url
        client = AsyncOpenAI(base_url=url, api_key=self.api_key, timeout=180)
        return OpenAIChatCompletionsModel(model=self.model, openai_client=client)

    # ------------------------------------------------------------ CrewAI (through LiteLLM)

    def crew_llm(self):
        from crewai import LLM as CrewLLM

        if self.provider == "ollama":  # same as Lab 9
            return CrewLLM(model=f"ollama_chat/{self.model}", base_url=self.base_url, temperature=0.2, timeout=180)
        if self.provider == "openrouter":
            return CrewLLM(model=f"openrouter/{self.model}", api_key=self.api_key, temperature=0.2, timeout=180)
        return CrewLLM(model=f"openai/{self.model}", base_url=self.base_url, api_key=self.api_key,
                       temperature=0.2, timeout=180)
