"""Adapter for a local model served by Ollama (free, runs on your laptop).

Setup (once):
  1. Install Ollama from https://ollama.com (free).
  2. In a terminal:  ollama pull llama3.2:3b     (about 2 GB; needs ~8 GB RAM)
  3. Ollama listens on http://127.0.0.1:11434 while it is running.

Any Ollama model that supports tools will work. Write the exact model name in
your design note. This adapter uses only the Python standard library.

Reference: the /api/chat endpoint in Ollama's API documentation
(github.com/ollama/ollama, docs/api.md). If your Ollama version returns a
different shape, fix _parse() and say what you changed in your design note.
"""
import json
import urllib.error
import urllib.request

from .base import ModelReply, ToolCall


class OllamaModel:
    def __init__(self, model="llama3.2:3b", host="http://127.0.0.1:11434", temperature=0.0, timeout=300):
        self.model = model
        self.name = f"ollama:{model}"
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages, tools):
        payload = {
            "model": self.model,
            "messages": [self._to_ollama(m) for m in messages],
            "tools": [{"type": "function", "function": t} for t in tools],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.host}. Is it running? ({exc})") from exc
        return self._parse(data)

    @staticmethod
    def _to_ollama(m):
        if m["role"] == "assistant" and m.get("tool_calls"):
            return {"role": "assistant", "content": m.get("content") or "",
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]}
        if m["role"] == "tool":
            return {"role": "tool", "content": m["content"], "tool_name": m.get("name", "")}
        return {"role": m["role"], "content": m.get("content") or ""}

    @staticmethod
    def _parse(data):
        msg = data.get("message") or {}
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_unparsed": args}
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, id=c.get("id") or f"call_{i}"))
        return ModelReply(text=msg.get("content") or "", tool_calls=calls)
