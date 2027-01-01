"""A tiny OpenAI-compatible server that pretends to be a model.

It lets the tests run the REAL path (OpenAI Agents SDK, CrewAI through LiteLLM, the MCP server and
tool calls) on any computer, without Ollama or the lab. It answers like a careful model would:
  drone agents  -> call the MCP tool check_target once, then return a DroneDecision
  analyst       -> call the MCP tool map_overview once, then write a brief
  planner       -> return a CommanderPlan
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _tool(tools, suffix):
    for t in tools or []:
        name = t.get("function", {}).get("name", "")
        if name == suffix or name.endswith(suffix):
            return name
    return None


class Handler(BaseHTTPRequestHandler):
    calls: list[str] = []

    def log_message(self, *args):  # quiet
        pass

    delay = 0.0  # seconds, to imitate a slow local model

    def do_POST(self):
        time.sleep(Handler.delay)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body.get("messages", [])
        tools = body.get("tools")
        all_text = " ".join(_text(m.get("content")) for m in msgs)
        system = _text(msgs[0].get("content")) if msgs else ""
        used_tool = any(m.get("role") == "tool" for m in msgs)
        content, tool_call = None, None

        if "onboard agent of search-and-rescue drone" in system:
            Handler.calls.append("drone")
            user = next(m for m in msgs if m.get("role") == "user")
            ctx = json.loads(_text(user["content"]))
            cands = ctx["candidates"]
            name = _tool(tools, "check_target")
            if cands and name and not used_tool:
                x, y = cands[0]["target"]
                tool_call = (name, {"drone_id": ctx["me"]["id"], "x": x, "y": y})
            elif cands:
                pick = 1 if ctx.get("blocked_by_safety") and len(cands) > 1 else 0
                content = json.dumps({"action": "explore", "candidate": pick, "reason": "checked with safety"})
            else:
                content = json.dumps({"action": "hold", "reason": "sector done", "request_reassignment": True,
                                      "message_to_commander": "my sector is explored"})
        elif "Situation Analyst" in all_text and "Mission Planner" not in system:
            Handler.calls.append("analyst")
            name = _tool(tools, "map_overview")
            if name and not used_tool:
                tool_call = (name, {})
            else:
                content = "Brief: the map was read with map_overview. Spread the drones over the least explored sectors."
        else:
            Handler.calls.append("planner")
            m = re.search(r"ONE sector: \[([0-9, ]*)\]", all_text)
            ids = [int(i) for i in m.group(1).split(",") if i.strip()] if m else [0]
            plan = {"assignments": [{"drone_id": d, "sector_id": [0, 2, 6, 8, 4, 1, 3, 5, 7][k % 9],
                                     "reason": "spread out"} for k, d in enumerate(ids)],
                    "summary": "spread the drones over the corners"}
            content = json.dumps(plan)

        message = {"role": "assistant", "content": content}
        finish = "stop"
        if tool_call:
            message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                                      "function": {"name": tool_call[0], "arguments": json.dumps(tool_call[1])}}]
            finish = "tool_calls"
        out = {"id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()),
               "model": body.get("model", "fake"),
               "choices": [{"index": 0, "message": message, "finish_reason": finish}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(port: int = 0) -> tuple[str, ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1", server
