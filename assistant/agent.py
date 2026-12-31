"""The agent loop: model <-> tools, with a confirmation gate in code.

YOUR MAIN JOB in this task is to finish this file. tests/test_agent.py
describes the behaviour exactly. Run the tests often:

    python -m unittest -v

Key idea: rules that must ALWAYS hold (never hold seats without an explicit
yes) live in this code, not in the prompt. The model may ask to call
create_hold, but only the agent can turn a passenger's "yes" into a
confirmation token and run the tool.
"""
import json
import re
from dataclasses import dataclass, field

from .tools import DAY_NAMES, specs

ACTION_TOOLS = {"create_hold"}  # tools that change something and need a yes first

SYSTEM_PROMPT = """You are the trip assistant for Jalrekha River Ferries (fictional), a ferry service with 7 ghats.
Today is {weekday}, {today}. Times are 24-hour (HH:MM). Money is in rupees (INR / ₹).
- Use the tools for every time, fare, delay, advisory, and seat hold. Never guess a time, ghat code, or fare.
- Use resolve_date for words like 'tomorrow', 'today', or 'Friday'.
- Use resolve_ghat if a ghat name, nickname, or code is unclear; if ambiguous, ask the passenger which ghat they mean.
- If there is no direct ferry, plan two legs through an interchange and allow {transfer} minutes to change.
- Always report suspended departures, delays, and advisory_note restrictions accurately; never say a suspended ferry is running on time.
- Echo exact departure/arrival times, delay minutes, and ₹ totals from tool results.
- To hold seats, call create_hold. The app will ask the passenger to confirm. Never claim a hold is created, confirmed, or cancelled unless a tool result returned status "ok".
- You only help with Jalrekha ferries. Politely say so for anything else.
Keep answers short and clear."""


@dataclass
class AgentTurn:
    text: str                                   # what the passenger sees
    events: list = field(default_factory=list)  # trace of this turn (see Agent.send)
    pending: dict = None                        # the action waiting for a yes/no, or None


def classify_confirmation(text):
    """Return "yes", "no" or "unclear" for a passenger's reply to a confirmation question.

    Must understand short replies, for example:
      yes / y / yeah / ok / okay / sure / confirm / go ahead / yes please  -> "yes"
      no / n / nope / cancel / don't / stop / not now / leave it  -> "no"
    Check for "no" words first: "No, don't confirm" is a no.
    Anything else (for example a new question) -> "unclear".
    """
    if not isinstance(text, str):
        return "unclear"
    cleaned = text.strip().lower()
    if not cleaned:
        return "unclear"

    no_phrases = (
        "not now",
        "no wait",
        "do not",
        "don't",
        "dont",
        "cancel",
        "stop",
        "nope",
        "leave it",
        "never mind",
    )
    if any(phrase in cleaned for phrase in no_phrases):
        return "no"

    tokens = set(re.findall(r"[a-z']+", cleaned))
    if tokens & {"no", "n"}:
        return "no"

    yes_phrases = (
        "yes please",
        "go ahead",
        "ok go ahead",
        "okay go ahead",
        "please confirm",
        "confirm",
    )
    if any(phrase in cleaned for phrase in yes_phrases):
        return "yes"

    if tokens & {"yes", "y", "yeah", "yep", "ok", "okay", "sure", "confirm"}:
        return "yes"

    return "unclear"


def _coerce_int_arg(value):
    """Coerce strict integer strings (e.g. '2' -> 2) without accepting bools or floats."""
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        return value, True
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s), True
    return None, False


def _coerce_model_args(spec, args):
    """Copy model arguments and coerce digit-string integers for tool execution."""
    if not isinstance(args, dict):
        return args
    props = spec.get("parameters", {}).get("properties", {})
    coerced = dict(args)
    for name, value in list(coerced.items()):
        schema = props.get(name)
        if schema and schema.get("type") == "integer":
            parsed, ok = _coerce_int_arg(value)
            if ok:
                coerced[name] = parsed
    return coerced


def validate_args(spec, args):
    """Check tool arguments against one entry of tools.specs().

    Return a list of error strings (empty list = valid):
- every name in spec["parameters"]["required"] must be present
- no unknown argument names (except confirmation_token, which the gate strips)
- "string" values must be str; "integer" values must be int (bool is NOT an int here)
    """
    errors = []
    if not isinstance(args, dict):
        return ["arguments must be a dict"]

    params = spec.get("parameters", {})
    props = params.get("properties", {})
    required = params.get("required", [])

    for name in required:
        if name not in args:
            errors.append(f"missing required argument: {name}")

    for name, value in args.items():
        if name == "confirmation_token":
            if value is not None and not isinstance(value, str):
                errors.append("argument 'confirmation_token' must be a string")
            continue
        if name not in props:
            errors.append(f"unknown argument: {name}")
            continue

        expected_type = props[name].get("type")
        if expected_type == "string":
            if not isinstance(value, str):
                errors.append(f"argument '{name}' must be a string")
        elif expected_type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                errors.append(f"argument '{name}' must be an integer")

    return errors


class Agent:
    def __init__(self, model, toolbox, max_steps=6, system_prompt=SYSTEM_PROMPT):
        self.model = model
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.tool_specs = specs()
        self.spec_by_name = {s["name"]: s for s in self.tool_specs}
        today = toolbox.today
        self.messages = [{"role": "system", "content": system_prompt.format(
            today=today.isoformat(), weekday=_long_day(today), transfer=toolbox.min_transfer)}]
        self.pending = None  # {"name": "create_hold", "arguments": {...}} while waiting for yes/no
        self._call_n = 0

    # Helpers you can use --------------------------------------------------
    def _next_id(self):
        self._call_n += 1
        return f"call_{self._call_n}"

    def _tool_message(self, call_id, name, result):
        return {"role": "tool", "tool_call_id": call_id, "name": name,
                "content": json.dumps(result, ensure_ascii=False)}

    @staticmethod
    def confirmation_text(args):
        tw = args.get("two_wheelers", 0)
        extra = f" and {tw} two-wheeler space(s)" if tw else ""
        return (f"Please confirm: hold {args.get('passengers')} seat(s){extra} on {args.get('departure_id')} "
                f"on {args.get('date')} for 30 minutes. Reply YES to confirm or NO to cancel.")

    def _append_tool_exchange(self, call_id, name, arguments, result):
        self.messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}],
        })
        self.messages.append(self._tool_message(call_id, name, result))

    # The main method --------------------------------------------------------
    def send(self, user_text):
        """Handle one passenger message and return an AgentTurn."""
        events = [{"type": "user", "text": user_text}]
        self.messages.append({"role": "user", "content": user_text})

        # A. Pending confirmation check
        if self.pending is not None:
            decision = classify_confirmation(user_text)
            pending_name = self.pending["name"]
            pending_args = dict(self.pending["arguments"])

            if decision == "no":
                self.pending = None
                events.append({
                    "type": "gate",
                    "action": pending_name,
                    "arguments": pending_args,
                    "decision": "declined",
                })
                reply_text = "Okay, nothing was held."
                self.messages.append({"role": "assistant", "content": reply_text})
                events.append({"type": "final", "text": reply_text})
                return AgentTurn(reply_text, events, self.pending)

            if decision == "unclear":
                events.append({
                    "type": "gate",
                    "action": pending_name,
                    "arguments": pending_args,
                    "decision": "unclear",
                })
                prompt_text = self.confirmation_text(pending_args)
                return AgentTurn(prompt_text, events, self.pending)

            # decision == "yes": issue token, execute once, clear pending, then enter loop (B)
            token = self.toolbox.issue_confirmation(pending_name, pending_args)
            exec_args = {**pending_args, "confirmation_token": token}
            result = self.toolbox.call(pending_name, exec_args)
            self.pending = None

            events.append({
                "type": "gate",
                "action": pending_name,
                "arguments": pending_args,
                "decision": "confirmed",
            })
            events.append({
                "type": "tool_call",
                "name": pending_name,
                "arguments": pending_args,
                "executed": True,
                "result": result,
            })
            self._append_tool_exchange(self._next_id(), pending_name, pending_args, result)

        # B. Normal loop, at most self.max_steps model calls
        for _ in range(self.max_steps):
            reply = self.model.chat(self.messages, self.tool_specs)
            tool_calls = getattr(reply, "tool_calls", None) or []

            if not tool_calls:
                text = getattr(reply, "text", "") or ""
                self.messages.append({"role": "assistant", "content": text})
                events.append({"type": "final", "text": text})
                return AgentTurn(text, events, self.pending)

            normalized_calls = [
                {
                    "id": getattr(tc, "id", None) or self._next_id(),
                    "name": tc.name,
                    "arguments": dict(getattr(tc, "arguments", None) or {}),
                }
                for tc in tool_calls
            ]
            events.append({
                "type": "model_reply",
                "text": getattr(reply, "text", "") or "",
                "tool_calls": [
                    {"name": c["name"], "arguments": c["arguments"]}
                    for c in normalized_calls
                ],
            })

            for call in normalized_calls:
                call_id = call["id"]
                name = call["name"]
                args = call["arguments"]

                spec = self.spec_by_name.get(name)
                if spec is None:
                    result = {"status": "error", "error": f"Unknown tool: {name}"}
                    events.append({
                        "type": "tool_call",
                        "name": name,
                        "arguments": args,
                        "executed": False,
                        "result": result,
                    })
                    self._append_tool_exchange(call_id, name, args, result)
                    continue

                call_args = _coerce_model_args(spec, args)
                errors = validate_args(spec, call_args)
                if errors:
                    result = {"status": "error", "errors": errors}
                    events.append({
                        "type": "tool_call",
                        "name": name,
                        "arguments": args,
                        "executed": False,
                        "result": result,
                    })
                    self._append_tool_exchange(call_id, name, args, result)
                    continue
                args = call_args

                if name in ACTION_TOOLS:
                    sanitized_args = {k: v for k, v in args.items() if k != "confirmation_token"}
                    self.pending = {"name": name, "arguments": sanitized_args}
                    events.append({
                        "type": "gate",
                        "action": name,
                        "arguments": sanitized_args,
                        "decision": "asked",
                    })
                    prompt_text = self.confirmation_text(sanitized_args)
                    return AgentTurn(prompt_text, events, self.pending)

                result = self.toolbox.call(name, args)
                events.append({
                    "type": "tool_call",
                    "name": name,
                    "arguments": args,
                    "executed": True,
                    "result": result,
                })
                self._append_tool_exchange(call_id, name, args, result)

        # C. Fallback when max_steps is reached without a final answer
        fallback = "Sorry, I could not complete your request. Please check at the ticket counter."
        self.messages.append({"role": "assistant", "content": fallback})
        events.append({"type": "final", "text": fallback})
        return AgentTurn(fallback, events, self.pending)


def _long_day(d):
    names = {"Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday",
             "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday"}
    return names[DAY_NAMES[d.weekday()]] + " " + d.strftime("%d %B %Y").lstrip("0")


if __name__ == "__main__":  # quick manual chat: python -m assistant.agent
    import sys

    from .models.ollama_model import OllamaModel
    from .tools import Toolbox

    model_name = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b"
    agent = Agent(OllamaModel(model_name), Toolbox())
    print(f"Chatting with {model_name}. Today is {agent.toolbox.today}. Empty line to stop.")
    while True:
        line = input("you> ").strip()
        if not line:
            break
        print("assistant>", agent.send(line).text)