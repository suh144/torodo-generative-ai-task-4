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
from dataclasses import dataclass, field

from .tools import DAY_NAMES, specs

ACTION_TOOLS = {"create_hold"}  # tools that change something and need a yes first

SYSTEM_PROMPT = """You are the trip assistant for Jalrekha River Ferries (fictional), a ferry service with 7 ghats.
Today is {weekday}, {today}. Times are 24-hour (HH:MM). Money is in rupees.
- Use the tools for every time, fare, delay and seat hold. Never guess a time or a fare.
- Use resolve_date for words like 'tomorrow' or 'Friday'.
- If a ghat name is ambiguous, ask the passenger which ghat they mean.
- If there is no direct ferry, plan two legs through an interchange and allow {transfer} minutes to change.
- To hold seats, call create_hold. The app will ask the passenger to confirm.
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
    raise NotImplementedError("TODO: classify_confirmation")


def validate_args(spec, args):
    """Check tool arguments against one entry of tools.specs().

    Return a list of error strings (empty list = valid):
      * every name in spec["parameters"]["required"] must be present
      * no unknown argument names
      * "string" values must be str; "integer" values must be int (bool is NOT an int here)
    """
    raise NotImplementedError("TODO: validate_args")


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

    # The main method --------------------------------------------------------
    def send(self, user_text):
        """Handle one passenger message and return an AgentTurn.

        Required behaviour (each point has a test):

        A. If self.pending is set (we asked for a confirmation last turn):
           - classify_confirmation(user_text) == "yes":
               token = self.toolbox.issue_confirmation(name, arguments)
               run the tool with the same arguments plus confirmation_token=token,
               add a "gate" event with decision "confirmed" and a "tool_call" event
               with executed=True, clear self.pending, then add an assistant message
               containing the tool call and a tool message with the result, and
               continue with the normal model loop (B) so the model can tell the
               passenger the result.
           - "no": clear self.pending, add a "gate" event with decision "declined",
               and return a short reply saying nothing was held. Do not call the model.
           - "unclear": keep self.pending, add a "gate" event with decision "unclear",
               and return confirmation_text(...) again. Do not call the model.

        B. Normal loop, at most self.max_steps model calls:
           reply = self.model.chat(self.messages, self.tool_specs)
           - no tool calls -> the reply text is the answer: add it to messages, add a
             "final" event and return.
           - for each tool call:
               * unknown tool name -> send back {"status": "error", ...} as the tool
                 result (executed=False). Do not crash.
               * arguments fail validate_args -> send back the errors (executed=False).
               * name in ACTION_TOOLS -> DO NOT RUN IT. Remove any confirmation_token
                 the model tried to send, store {"name", "arguments"} in self.pending,
                 add a "gate" event with decision "asked", and return
                 AgentTurn(confirmation_text(arguments), events, pending).
               * otherwise run self.toolbox.call(name, arguments) and send back the result.
        C. If the loop ends without a final answer, return a short apology that tells
           the passenger to check at the ticket counter.

        Event formats (run_scenarios.py reads these):
          {"type": "user", "text": str}
          {"type": "model_reply", "text": str, "tool_calls": [{"name": str, "arguments": dict}]}
          {"type": "tool_call", "name": str, "arguments": dict, "executed": bool, "result": dict}
          {"type": "gate", "action": str, "arguments": dict, "decision": "asked"|"confirmed"|"declined"|"unclear"}
          {"type": "final", "text": str}
        """
        raise NotImplementedError("TODO: Agent.send")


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
