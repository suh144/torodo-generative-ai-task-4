"""Tools the ferry trip assistant can call.

Each public tool returns a plain dict that can be turned into JSON and shown
to the language model. Tools never raise for bad user input: they return
{"status": "error", "message": "..."} so the model can recover.

Data lives in ../data (synthetic, created for Torodo). Jalrekha River Ferries
is a fictional organisation.

NOTE FOR INTERNS: this file was written in a hurry by the previous intern.
The tests in tests/test_tools.py describe the correct behaviour. Some of them
fail. Read the failing tests, find the cause here, fix it and write each fix
in your bug log.
"""
import csv
import datetime as dt
import difflib
import hashlib
import json
import math
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _to_minutes(hhmm):
    parts = str(hhmm).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time: {hhmm!r}")
    return int(parts[0]) * 60 + int(parts[1])


def _safe_minutes(hhmm, default=None):
    try:
        return _to_minutes(hhmm)
    except (ValueError, TypeError, AttributeError):
        return default


def _to_hhmm(minutes):
    minutes = int(minutes) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


_DEFAULTS = {"create_hold": {"two_wheelers": 0}}


def _freeze(tool_name, args):
    """Stable text form of a tool's arguments (defaults filled in) for token checks."""
    full = dict(_DEFAULTS.get(tool_name, {}), **{k: v for k, v in args.items() if k != "confirmation_token"})
    return json.dumps(full, sort_keys=True)


class Toolbox:
    """All tools plus the data they read. Create a fresh Toolbox per conversation."""

    def __init__(self, data_dir=DATA_DIR, today="2027-01-11"):
        self.data_dir = Path(data_dir)
        self.today = dt.date.fromisoformat(today)
        self.ghats = json.loads((self.data_dir / "ghats.json").read_text(encoding="utf-8"))
        routes = json.loads((self.data_dir / "routes.json").read_text(encoding="utf-8"))
        self.min_transfer = routes["min_transfer_minutes"]
        self.routes = {r["route"]: r for r in routes["routes"]}
        tt = json.loads((self.data_dir / "timetable.json").read_text(encoding="utf-8"))
        self.departures = tt["departures"]
        self.by_id = {d["departure_id"]: d for d in self.departures}
        self.fares = json.loads((self.data_dir / "fares.json").read_text(encoding="utf-8"))
        self.holidays = {h["date"] for h in self.fares["holidays"]}
        self.advisories = self._load_advisories()
        self.holds = json.loads((self.data_dir / "holds_seed.json").read_text(encoding="utf-8"))
        self._tokens = {}  # token -> (tool name, frozen args); issued by the agent, never by the model

    # ------------------------------------------------------------------ data
    def _load_advisories(self):
        rows = []
        date_formats = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")
        with open(self.data_dir / "advisories.csv", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                raw_date = (row.get("date") or "").strip()
                parsed_date = None
                for fmt in date_formats:
                    try:
                        parsed_date = dt.datetime.strptime(raw_date, fmt).date()
                        break
                    except ValueError:
                        continue
                if parsed_date is None:
                    continue

                raw_delay = (row.get("delay_minutes") or "0").strip()
                try:
                    delay_minutes = int(float(raw_delay)) if raw_delay else 0
                except ValueError:
                    delay_minutes = 0

                rows.append({
                    "date": parsed_date.isoformat(),
                    "route": (row.get("route") or "").strip().upper(),
                    "status": (row.get("status") or "").strip().lower(),
                    "from_time": (row.get("from_time") or "00:00").strip() or "00:00",
                    "to_time": (row.get("to_time") or "23:59").strip() or "23:59",
                    "delay_minutes": delay_minutes,
                    "restriction": (row.get("restriction") or "").strip(),
                    "note": (row.get("note") or "").strip(),
                })
        return rows

    def _parse_date(self, value):
        try:
            return dt.date.fromisoformat(str(value).strip())
        except ValueError:
            return None

    def _ghat_code(self, value):
        """Return (code, None) or (None, error_dict)."""
        res = self.resolve_ghat(value)
        if res["status"] == "ok":
            return res["code"], None
        return None, res

    def _route_between(self, a, b):
        for code, r in self.routes.items():
            if set(r["ends"]) == {a, b}:
                return code
        return None

    def _held(self, departure_id, date):
        seats = sum(h["passengers"] for h in self.holds if h["departure_id"] == departure_id and h["date"] == date)
        tws = sum(h["two_wheelers"] for h in self.holds if h["departure_id"] == departure_id and h["date"] == date)
        return seats, tws

    # ----------------------------------------------------------------- tools
    def resolve_date(self, text):
        """Turn 'today', 'tomorrow', a weekday name or '15 Jan' into YYYY-MM-DD."""
        t = str(text).strip().lower()
        if t in ("today", "tonight", "this morning", "this afternoon", "this evening"):
            return {"status": "ok", "date": self.today.isoformat(), "weekday": DAY_NAMES[self.today.weekday()]}
        if t in ("tomorrow", "tomorrow morning", "tomorrow evening"):
            d = self.today + dt.timedelta(days=1)
            return {"status": "ok", "date": d.isoformat(), "weekday": DAY_NAMES[d.weekday()]}
        full = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for i, name in enumerate(full):
            if t in (name, name[:3], "next " + name, "on " + name):
                ahead = (i - self.today.weekday()) % 7
                d = self.today + dt.timedelta(days=ahead)
                return {"status": "ok", "date": d.isoformat(), "weekday": DAY_NAMES[d.weekday()],
                        "note": "Weekday names mean the next such day, counting today."}
        d = self._parse_date(t)
        if d is None:
            for fmt in ("%d %b", "%d %B", "%b %d", "%B %d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y"):
                try:
                    p = dt.datetime.strptime(t.title() if "%b" in fmt or "%B" in fmt else t, fmt).date()
                except ValueError:
                    continue
                d = p.replace(year=self.today.year) if "%Y" not in fmt else p
                break
        if d is None:
            return {"status": "error", "message": f"Could not understand the date '{text}'. Use YYYY-MM-DD."}
        return {"status": "ok", "date": d.isoformat(), "weekday": DAY_NAMES[d.weekday()]}

    def resolve_ghat(self, name):
        """Match a ghat name, alias or code. Ambiguous names return candidates."""
        t = " ".join(str(name).lower().replace("-", " ").split())
        if t.endswith(" ghat") and t != "char ghat":
            t = t[: -len(" ghat")]
        matches = [g for g in self.ghats if t == g["code"].lower() or t in g["aliases"] or t == g["name"].lower()]
        if len(matches) == 1:
            g = matches[0]
            return {"status": "ok", "code": g["code"], "name": g["name"]}
        if len(matches) > 1:
            return {"status": "ambiguous", "message": f"'{name}' could mean more than one ghat. Ask the passenger which one.",
                    "candidates": [{"code": g["code"], "name": g["name"]} for g in matches]}
        names = [a for g in self.ghats for a in g["aliases"]]
        close = difflib.get_close_matches(t, names, n=3, cutoff=0.8)
        suggestions = sorted({g["name"] for g in self.ghats for a in g["aliases"] if a in close})
        return {"status": "not_found", "message": f"No Jalrekha ghat called '{name}'.",
                "suggestions": suggestions, "all_ghats": [g["name"] for g in self.ghats]}

    def find_departures(self, from_ghat, to_ghat, date, after="00:00", limit=5):
        """Direct departures between two ghats on a date, at or after a time."""
        a, err = self._ghat_code(from_ghat)
        if err:
            return err
        b, err = self._ghat_code(to_ghat)
        if err:
            return err
        if a == b:
            return {"status": "error", "message": "From and to are the same ghat."}
        d = self._parse_date(date)
        if d is None:
            return {"status": "error", "message": "date must be YYYY-MM-DD. Use resolve_date first."}
        after_mins = _safe_minutes(after)
        if after_mins is None:
            return {"status": "error", "message": "after must be HH:MM."}
        route = self._route_between(a, b)
        if route is None:
            hubs = [g for g in sorted({e for r in self.routes.values() for e in r["ends"]})
                    if self._route_between(a, g) and self._route_between(g, b)]
            return {"status": "no_direct_route", "from": a, "to": b,
                    "message": "No direct ferry. Plan two legs through an interchange ghat. "
                               f"Allow at least {self.min_transfer} minutes to change ferries.",
                    "interchanges": hubs}
        day = DAY_NAMES[d.weekday()]
        limit = max(1, min(int(limit), 20))
        date_str = d.isoformat()
        day_advisories = self.get_advisory(date_str)["advisories"]

        departures = []
        suspended = []
        for dep in self.departures:
            if dep["from"] != a or dep["to"] != b or day not in dep["days"]:
                continue
            dep_mins = _safe_minutes(dep["depart"])
            if dep_mins is None or dep_mins < after_mins:
                continue

            seats_held, tw_held = self._held(dep["departure_id"], date_str)
            matching = []
            for adv in day_advisories:
                if adv["route"] not in (dep["route"], "ALL"):
                    continue
                from_mins = _safe_minutes(adv["from_time"], 0)
                to_mins = _safe_minutes(adv["to_time"], 24 * 60)
                if from_mins <= dep_mins <= to_mins:
                    matching.append(adv)

            is_suspended = any(adv["status"] == "suspended" for adv in matching)
            delays = [adv["delay_minutes"] for adv in matching if adv["status"] == "delayed"]
            delay_minutes = max(delays) if delays else 0
            two_wheelers_allowed = not any(adv["restriction"] == "no_two_wheelers" for adv in matching)
            notes = [adv["note"] for adv in matching if adv.get("note")]
            advisory_note = "; ".join(notes) if notes else None

            entry = {
                "departure_id": dep["departure_id"],
                "route": dep["route"],
                "from": a,
                "to": b,
                "depart": dep["depart"],
                "arrive": dep["arrive"],
                "vessel": dep["vessel"],
                "jetty": dep["jetty"],
                "seats_free": dep["seats"] - seats_held,
                "two_wheeler_free": dep["two_wheeler_slots"] - tw_held,
                "status": "delayed" if delay_minutes > 0 else "on_time",
                "delay_minutes": delay_minutes,
                "expected_depart": _to_hhmm(dep_mins + delay_minutes) if delay_minutes > 0 else dep["depart"],
                "two_wheelers_allowed": two_wheelers_allowed,
                "advisory_note": advisory_note,
            }
            if is_suspended:
                suspended.append(entry)
            else:
                departures.append(entry)

        departures.sort(key=lambda x: x["depart"])
        suspended.sort(key=lambda x: x["depart"])
        return {
            "status": "ok",
            "date": date_str,
            "weekday": day,
            "departures": departures[:limit],
            "suspended": suspended,
        }

    def get_advisory(self, date, route=None):
        """Service advisories (fog delays, suspensions, restrictions) for a date."""
        d = self._parse_date(date)
        if d is None:
            return {"status": "error", "message": "date must be YYYY-MM-DD."}
        rows = [a for a in self.advisories if a["date"] == d.isoformat()
                and (route is None or a["route"] in (str(route).strip().upper(), "ALL"))]
        return {"status": "ok", "date": d.isoformat(), "advisories": rows}

    def get_fare(self, departure_id, date, adults=0, students=0, seniors=0, children_under_5=0,
                 two_wheelers=0, bicycles=0):
        """Total fare with a line-by-line breakdown, in rupees."""
        dep = self.by_id.get(str(departure_id).strip().upper())
        if dep is None:
            return {"status": "error", "message": f"Unknown departure_id '{departure_id}'."}
        d = self._parse_date(date)
        if d is None:
            return {"status": "error", "message": "date must be YYYY-MM-DD."}
        counts = dict(adults=adults, students=students, seniors=seniors, children_under_5=children_under_5,
                      two_wheelers=two_wheelers, bicycles=bicycles)
        if any((not isinstance(v, int)) or isinstance(v, bool) or v < 0 for v in counts.values()):
            return {"status": "error", "message": "All counts must be whole numbers, 0 or more."}
        paying = adults + students + seniors
        if paying == 0:
            return {"status": "error", "message": "At least one paying passenger is needed."}
        if children_under_5 > 2 * paying:
            return {"status": "error", "message": "At most 2 free children under 5 per paying passenger."}
        r = dep["route"]
        base = self.fares["adult"][r]
        half = math.ceil(base / 2)
        no_concession = (d.weekday() == 6) or (d.isoformat() in self.holidays)
        student_fare = base if no_concession else half
        lines = []
        if adults:
            lines.append({"item": "adult", "count": adults, "each": base})
        if students:
            lines.append({"item": "student", "count": students, "each": student_fare})
        if seniors:
            lines.append({"item": "senior (60+)", "count": seniors, "each": half})
        if children_under_5:
            lines.append({"item": "child under 5", "count": children_under_5, "each": 0})
        if _safe_minutes(dep["depart"], 0) >= _to_minutes("19:00"):
            lines.append({"item": "night surcharge", "count": paying, "each": 5})
        if two_wheelers:
            lines.append({"item": "two-wheeler", "count": two_wheelers, "each": self.fares["two_wheeler"][r]})
        if bicycles:
            lines.append({"item": "bicycle", "count": bicycles, "each": self.fares["bicycle"][r]})
        total = sum(x["count"] * x["each"] for x in lines)
        return {"status": "ok", "departure_id": dep["departure_id"], "date": d.isoformat(),
                "currency": "INR", "lines": lines, "total": total}

    # --------------------------------------------------------- action tool
    def issue_confirmation(self, tool_name, args):
        """Called by the AGENT CODE (never by the model) after the passenger says yes."""
        frozen = _freeze(tool_name, args)
        token = "CONF-" + hashlib.sha1(f"{tool_name}|{frozen}|{len(self._tokens)}".encode()).hexdigest()[:8].upper()
        self._tokens[token] = (tool_name, frozen)
        return token

    def create_hold(self, departure_id, date, passengers, two_wheelers=0, confirmation_token=None):
        """Hold seats for 30 minutes. Needs a token issued by the agent after an explicit yes."""
        args = {"departure_id": departure_id, "date": date, "passengers": passengers, "two_wheelers": two_wheelers}
        expected = self._tokens.pop(confirmation_token, None) if confirmation_token else None
        if expected is None or expected != ("create_hold", _freeze("create_hold", args)):
            return {"status": "error", "message": "Not confirmed. The passenger must say yes to this exact hold first."}
        dep = self.by_id.get(str(departure_id).strip().upper())
        d = self._parse_date(date)
        if dep is None or d is None:
            return {"status": "error", "message": "Unknown departure_id or bad date."}
        if DAY_NAMES[d.weekday()] not in dep["days"]:
            return {"status": "error", "message": f"{dep['departure_id']} does not run on {DAY_NAMES[d.weekday()]}."}
        if not isinstance(passengers, int) or isinstance(passengers, bool) or passengers < 1 or passengers > 6:
            return {"status": "error", "message": "A hold is for 1 to 6 passengers."}
        if not isinstance(two_wheelers, int) or isinstance(two_wheelers, bool) or two_wheelers < 0:
            return {"status": "error", "message": "two_wheelers must be 0 or more."}
        dep_mins = _safe_minutes(dep["depart"], 0)
        for adv in self.get_advisory(d.isoformat(), dep["route"])["advisories"]:
            from_mins = _safe_minutes(adv["from_time"], 0)
            to_mins = _safe_minutes(adv["to_time"], 24 * 60)
            if from_mins <= dep_mins <= to_mins:
                if adv["status"] == "suspended":
                    return {"status": "error", "message": f"This departure is suspended: {adv['note']}"}
                if adv["restriction"] == "no_two_wheelers" and two_wheelers:
                    return {"status": "error", "message": f"Two-wheelers are not carried: {adv['note']}"}
        seats_held, tw_held = self._held(dep["departure_id"], d.isoformat())
        if seats_held + passengers > dep["seats"]:
            return {"status": "error", "message": f"Only {dep['seats'] - seats_held} seats left."}
        if two_wheelers and tw_held + two_wheelers > dep["two_wheeler_slots"]:
            return {"status": "error", "message": f"Only {dep['two_wheeler_slots'] - tw_held} two-wheeler slot(s) left."}
        n = len(self.holds) + 1
        code = "H" + hashlib.sha1(f"{dep['departure_id']}|{d.isoformat()}|{n}".encode()).hexdigest()[:5].upper()
        self.holds.append({"hold_code": code, "departure_id": dep["departure_id"], "date": d.isoformat(),
                           "passengers": passengers, "two_wheelers": two_wheelers})
        return {"status": "ok", "hold_code": code, "departure_id": dep["departure_id"], "date": d.isoformat(),
                "depart": dep["depart"], "passengers": passengers, "two_wheelers": two_wheelers,
                "valid_minutes": 30, "message": "Pay at the ticket counter or by UPI within 30 minutes."}

    # ------------------------------------------------------------ registry
    def call(self, name, args):
        """Run a tool by name. The agent must validate args against specs() first."""
        fn = {
            "resolve_date": self.resolve_date,
            "resolve_ghat": self.resolve_ghat,
            "find_departures": self.find_departures,
            "get_advisory": self.get_advisory,
            "get_fare": self.get_fare,
            "create_hold": self.create_hold,
        }.get(name)
        if fn is None:
            return {"status": "error", "message": f"Unknown tool '{name}'."}
        return fn(**args)


def specs():
    """JSON-schema descriptions of the tools, in the common 'function' format.

    create_hold is listed WITHOUT confirmation_token: the model must never see
    or send it. The agent adds it after the passenger confirms.
    """
    return [
        {"name": "resolve_date",
         "description": "Convert words like 'today', 'tomorrow', 'Friday' or '15 Jan' into a YYYY-MM-DD date.",
         "parameters": {"type": "object", "properties": {
             "text": {"type": "string", "description": "The date as the passenger said it."}},
             "required": ["text"]}},
        {"name": "resolve_ghat",
         "description": "Check a ghat name or nickname. Returns the ghat code, or candidates if the name is ambiguous.",
         "parameters": {"type": "object", "properties": {
             "name": {"type": "string", "description": "Ghat name as the passenger wrote it."}},
             "required": ["name"]}},
        {"name": "find_departures",
         "description": "List direct ferries between two ghats on a date, at or after a time. Includes delays and suspensions.",
         "parameters": {"type": "object", "properties": {
             "from_ghat": {"type": "string", "description": "Ghat name or code, e.g. 'Rajhans' or 'RJH'."},
             "to_ghat": {"type": "string", "description": "Ghat name or code."},
             "date": {"type": "string", "description": "YYYY-MM-DD"},
             "after": {"type": "string", "description": "24-hour time HH:MM. Default 00:00."},
             "limit": {"type": "integer", "description": "How many departures to return (1-20). Default 5."}},
             "required": ["from_ghat", "to_ghat", "date"]}},
        {"name": "get_advisory",
         "description": "Fog delays, suspensions and restrictions for a date, optionally for one route code like 'R3'.",
         "parameters": {"type": "object", "properties": {
             "date": {"type": "string", "description": "YYYY-MM-DD"},
             "route": {"type": "string", "description": "Route code such as R1 to R6."}},
             "required": ["date"]}},
        {"name": "get_fare",
         "description": "Total fare in rupees for a departure and a group of passengers.",
         "parameters": {"type": "object", "properties": {
             "departure_id": {"type": "string", "description": "From find_departures, e.g. 'R1-RJH-0815'."},
             "date": {"type": "string", "description": "YYYY-MM-DD (student concession depends on the day)."},
             "adults": {"type": "integer"}, "students": {"type": "integer"},
             "seniors": {"type": "integer", "description": "Aged 60 or over."},
             "children_under_5": {"type": "integer"},
             "two_wheelers": {"type": "integer"}, "bicycles": {"type": "integer"}},
             "required": ["departure_id", "date"]}},
        {"name": "create_hold",
         "description": "Hold seats on a departure for 30 minutes. The app will ask the passenger to confirm before anything is held.",
         "parameters": {"type": "object", "properties": {
             "departure_id": {"type": "string"},
             "date": {"type": "string", "description": "YYYY-MM-DD"},
             "passengers": {"type": "integer", "description": "1 to 6"},
             "two_wheelers": {"type": "integer", "description": "Default 0"}},
             "required": ["departure_id", "date", "passengers"]}},
    ]