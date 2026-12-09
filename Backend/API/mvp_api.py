"""MVP contract layer for the Smart House Data API (Seungjae).

Implements the parts of MVP_REQUIREMENTS.md that the data API owns, as a
separate module on top of the existing simulator in api.py:

  - Section 3: house-state-v1 observations built from the authoritative
    simulator (never reconstructed independently).
  - Section 4: policy-decision-v1 decisions and the inference-batch-v1
    batched inference contract (one correlated result per requestId,
    per-item errors never discard other results).
  - Section 7: scenario metadata / summaries, the feature catalog and
    feature vectors, and a demo step that validates commands through the
    same validator as api.py and applies them through the simulator.
  - Section 8: the demo uses valid seeded states only - a fixed demo date
    and a deterministic outdoor-temperature profile, so a demo run is
    reproducible and never depends on a live external data source.

The policy used here is the deterministic rule-based baseline
(policyVersion "rule-baseline-mvp-001"). It never mutates physical state:
it only proposes a requested state; the simulator decides outcomes.

Run:  python3 mvp_api.py        (port: MVP_API_PORT, default 8138)
"""

import json
import math
import os
import urllib.parse
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import api as core

# --------------------------------------------------------------------------
# Deterministic demo data (MVP section 8: valid seeded states)
# --------------------------------------------------------------------------

DEMO_DATE = date(2026, 1, 15)          # same date as the section 3 example
DEMO_SEED = 42
POLICY_VERSION = "rule-baseline-mvp-001"
TIME_STEP_MINUTES = 60


def demo_temps():
    """Deterministic outdoor temperatures for the demo date, {hour: tempC}.

    A fixed daily curve (cold Halifax winter day). No network access and no
    randomness beyond the fixed seed, so every run reproduces exactly.
    """
    out = {}
    for h in range(24):
        out[h] = round(-6.0 + 2.5 * math.sin((h - 9) / 24.0 * 2 * math.pi), 2)
    return out


def _frames(scenario):
    frames, _ = core.simulate_day(DEMO_DATE, "tou", scenario,
                                  temps=demo_temps())
    return frames


# --------------------------------------------------------------------------
# Section 3 - house-state-v1
# --------------------------------------------------------------------------

def build_house_state(scenario, step):
    """Build one house-state-v1 object from the simulator frame at `step`."""
    if scenario not in core.SCENARIOS:
        raise ValueError("unknown scenario '%s' - valid: %s"
                         % (scenario, ", ".join(sorted(core.SCENARIOS))))
    if not isinstance(step, int) or not (0 <= step <= 23):
        raise ValueError("step must be an integer 0-23")
    frame = _frames(scenario)[step]
    dt = datetime(DEMO_DATE.year, DEMO_DATE.month, DEMO_DATE.day, step)
    cents, _period = core.price_at("tou", dt)
    rooms = {}
    for zid, rf in frame["rooms"].items():
        rooms[zid] = {
            "occupied": frame["occupancy"]["rooms"][zid]["occupied"],
            "indoorTempC": rf["indoorTempC"],
            "lightOn": rf["lightOn"],
            "hvac": {
                "mode": rf["requestedHvacMode"],
                "targetC": rf["targetC"],
                "running": rf["hvacRunning"],
            },
        }
    return {
        "schemaVersion": "house-state-v1",
        "simulation": {
            "step": step,
            "timestamp": "%sT%02d:00:00-04:00" % (DEMO_DATE.isoformat(), step),
            "timeZone": "America/Halifax",
            "timeStepMinutes": TIME_STEP_MINUTES,
            "outdoorTempC": frame["outdoorTempC"],
        },
        "electricity": {"pricePerKwh": round(cents / 100.0, 5),
                        "currency": "CAD"},
        "household": {"anyoneHome": frame["occupancy"]["anyoneHome"]},
        "rooms": rooms,
    }


# --------------------------------------------------------------------------
# Section 7 - scenario metadata / summaries and the feature catalog
# --------------------------------------------------------------------------

SCENARIO_CATEGORY = {"routine": "daily", "home": "daily",
                     "travel": "absence"}


def scenario_metadata():
    """Scenario metadata in the shared shape: id, name, category, description."""
    return [{"id": sid, "name": s["name"],
             "category": SCENARIO_CATEGORY.get(sid, "general"),
             "description": s["description"]}
            for sid, s in sorted(core.SCENARIOS.items())]


def scenario_summary(scenario):
    """A one-day summary of a scenario, computed from the simulator."""
    frames = _frames(scenario)
    occupied_hours = {zid: 0 for zid in core.ROOM_IDS}
    for f in frames:
        for zid in core.ROOM_IDS:
            if f["occupancy"]["rooms"][zid]["occupied"]:
                occupied_hours[zid] += 1
    return {
        "id": scenario,
        "date": DEMO_DATE.isoformat(),
        "seed": DEMO_SEED,
        "steps": len(frames),
        "totalKwh": round(sum(f["totalKwh"] for f in frames), 3),
        "totalCostCad": round(sum(f["costIncrement"] for f in frames), 4),
        "occupiedHours": occupied_hours,
    }


FEATURE_CATALOG = [
    {"name": "outdoor_c", "unit": "degC", "description": "Outdoor temperature"},
    {"name": "hour", "unit": "hour", "description": "Hour of day, 0-23"},
    {"name": "month", "unit": "month", "description": "Month of year, 1-12"},
    {"name": "weekday", "unit": "weekday", "description": "Day of week, Mon=0"},
    {"name": "price_cents", "unit": "cents/kWh",
     "description": "Electricity price at that hour under the plan"},
    {"name": "is_peak", "unit": "0/1", "description": "Peak tariff period flag"},
    {"name": "zone_loss_kw_per_c", "unit": "kW/degC",
     "description": "Room heat-loss coefficient"},
    {"name": "setpoint_c", "unit": "degC",
     "description": "Effective room setpoint under the scenario"},
    {"name": "light_kw", "unit": "kW",
     "description": "Lighting load when the room light is on"},
]


def feature_vector(scenario, step, room):
    """Feature vector for one room at one step, in FEATURE_CATALOG order."""
    state = build_house_state(scenario, step)
    dt = datetime(DEMO_DATE.year, DEMO_DATE.month, DEMO_DATE.day, step)
    cents, period = core.price_at("tou", dt)
    zone = next(z for z in core.ZONES if z["id"] == room)
    vec = core.ml_features(state["simulation"]["outdoorTempC"], dt, cents,
                           period, zone)
    return {"schemaVersion": "feature-vector-v1", "scenario": scenario,
            "step": step, "room": room,
            "features": [f["name"] for f in FEATURE_CATALOG],
            "vector": vec}


# --------------------------------------------------------------------------
# Section 4 - policy-decision-v1 and inference-batch-v1
# --------------------------------------------------------------------------

def decide(state):
    """Deterministic rule-based baseline policy.

    Occupied room -> its normal setpoint; empty room in an occupied house ->
    setback; empty house -> the away safety floor. Lights follow the room's
    lighting hours while occupied. Returns a policy-decision-v1 object whose
    `commands` list contains only changes from the current state.
    """
    step = state["simulation"]["step"]
    anyone = state["household"]["anyoneHome"]
    requested = {}
    commands = []
    for zid, room in state["rooms"].items():
        zone = next(z for z in core.ZONES if z["id"] == zid)
        if room["occupied"]:
            target = core.zone_setpoint(zone, step)
        elif anyone:
            target = core.zone_setpoint(zone, step) - core.UNOCC_SETBACK_C
        else:
            target = core.AWAY_HEAT_C
        indoor = room["indoorTempC"]
        if indoor < target - 0.5:
            mode = "heat"
        elif indoor > target + 0.5:
            mode = "cool"
        else:
            mode = room["hvac"]["mode"] if room["hvac"]["running"] else "off"
        light_on = bool(room["occupied"] and step in zone["light_hours"])
        requested[zid] = {"lightOn": light_on, "hvacMode": mode,
                          "targetC": target}
        if light_on != room["lightOn"]:
            commands.append({"type": "set_light", "room": zid,
                             "on": light_on})
        if mode != room["hvac"]["mode"] or target != room["hvac"]["targetC"]:
            commands.append({"type": "set_hvac", "room": zid, "mode": mode,
                             "targetC": target})
    return {"schemaVersion": "policy-decision-v1",
            "policyVersion": POLICY_VERSION,
            "observationSchemaVersion": state["schemaVersion"],
            "deterministic": True,
            "requestedState": requested,
            "commands": commands}


def _validate_observation(obs):
    """Return an error string, or None when the observation is usable."""
    if not isinstance(obs, dict):
        return "observation must be an object"
    if obs.get("schemaVersion") != "house-state-v1":
        return "unsupported observation schemaVersion '%s'" \
            % obs.get("schemaVersion")
    sim = obs.get("simulation") or {}
    if not isinstance(sim.get("step"), int):
        return "simulation.step is required (integer)"
    if not isinstance(obs.get("household", {}).get("anyoneHome"), bool):
        return "household.anyoneHome is required (boolean)"
    rooms = obs.get("rooms")
    if not isinstance(rooms, dict) or not rooms:
        return "rooms is required"
    for zid, room in rooms.items():
        if zid not in core.ROOM_IDS:
            return "unknown room '%s'" % zid
        for field in ("occupied", "lightOn"):
            if not isinstance(room.get(field), bool):
                return "rooms.%s.%s is required (boolean)" % (zid, field)
        if not isinstance(room.get("indoorTempC"), (int, float)):
            return "rooms.%s.indoorTempC is required (number)" % zid
        hvac = room.get("hvac") or {}
        if hvac.get("mode") not in ("off", "heat", "cool", "auto"):
            return "rooms.%s.hvac.mode is invalid" % zid
        if not isinstance(hvac.get("targetC"), (int, float)):
            return "rooms.%s.hvac.targetC is required (number)" % zid
    return None


def run_batch(body):
    """inference-batch-v1: one correlated result per requestId.

    A batch-level problem (bad schema version, unsupported policy version)
    fails the whole call explicitly. A bad item returns its own error and
    never discards the successful decisions of the other items.
    """
    if not isinstance(body, dict) \
            or body.get("schemaVersion") != "inference-batch-v1":
        return 400, {"error": "schemaVersion must be 'inference-batch-v1'"}
    if body.get("policyVersion") != POLICY_VERSION:
        return 400, {"error": "unsupported policyVersion '%s' - this service "
                              "serves '%s'"
                              % (body.get("policyVersion"), POLICY_VERSION)}
    requests = body.get("requests")
    if not isinstance(requests, list) or not requests:
        return 400, {"error": "'requests' must be a non-empty list"}
    results = []
    seen = set()
    for req in requests:
        rid = req.get("requestId") if isinstance(req, dict) else None
        if not rid:
            results.append({"requestId": None, "status": "error",
                            "error": {"code": "missing_request_id",
                                      "message": "requestId is required"}})
            continue
        if rid in seen:
            results.append({"requestId": rid, "status": "error",
                            "error": {"code": "duplicate_request_id",
                                      "message": "requestId must be unique "
                                                 "within the batch"}})
            continue
        seen.add(rid)
        err = _validate_observation(req.get("observation"))
        if err:
            results.append({"requestId": rid, "status": "error",
                            "error": {"code": "invalid_observation",
                                      "message": err}})
            continue
        results.append({"requestId": rid, "status": "ok",
                        "decision": decide(req["observation"])})
    return 200, {"schemaVersion": "inference-batch-v1",
                 "policyVersion": POLICY_VERSION, "results": results}


# --------------------------------------------------------------------------
# Section 7/8 - demo step: validate, apply through the simulator, report
# --------------------------------------------------------------------------

def demo_step(body):
    """Apply one decision's commands for one step and return demo-step-v1.

    Commands are validated by the same validator as api.py; invalid commands
    are rejected and recorded in the result, never silently coerced.
    """
    scenario = body.get("scenario", "routine")
    step = body.get("step")
    decision = body.get("decision") or {}
    try:
        state = build_house_state(scenario, step)
    except ValueError as e:
        return 400, {"error": str(e)}
    commands = decision.get("commands")
    per_room, errors = core.validate_commands(commands)
    if errors:
        return 200, {"schemaVersion": "demo-step-v1", "state": state,
                     "decision": decision,
                     "validation": {"status": "rejected", "errors": errors},
                     "nextState": None}
    overrides = {step: per_room} if per_room else {}
    frames, _ = core.simulate_day(DEMO_DATE, "tou", scenario,
                                  temps=demo_temps(), overrides=overrides)
    frame = frames[step]
    next_state = build_house_state(scenario, step)
    for zid, rf in frame["rooms"].items():
        next_state["rooms"][zid].update({
            "indoorTempC": rf["indoorTempC"], "lightOn": rf["lightOn"],
            "hvac": {"mode": rf["requestedHvacMode"],
                     "targetC": rf["targetC"],
                     "running": rf["hvacRunning"]}})
    return 200, {"schemaVersion": "demo-step-v1", "state": state,
                 "decision": decision,
                 "validation": {"status": "ok", "errors": []},
                 "nextState": next_state}


# --------------------------------------------------------------------------
# HTTP surface
# --------------------------------------------------------------------------

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        one = lambda k, d=None: (q.get(k) or [d])[0]
        try:
            if u.path == "/health":
                return self._send(200, {"ok": True, "service": "ai-house-mvp-api",
                                        "policyVersion": POLICY_VERSION,
                                        "schemas": ["house-state-v1",
                                                    "policy-decision-v1",
                                                    "inference-batch-v1",
                                                    "demo-step-v1"]})
            if u.path == "/api/mvp/scenarios":
                return self._send(200, {
                    "scenarios": scenario_metadata(),
                    "summaries": {sid: scenario_summary(sid)
                                  for sid in core.SCENARIOS}})
            if u.path == "/api/mvp/features":
                return self._send(200, {"catalog": FEATURE_CATALOG,
                                        "order": core.FEATURES})
            if u.path == "/api/mvp/features/vector":
                room = one("room", "living")
                if room not in core.ROOM_IDS:
                    return self._send(400, {"error": "unknown room '%s'" % room})
                return self._send(200, feature_vector(
                    one("scenario", "routine"), int(one("step", "7")), room))
            if u.path == "/api/mvp/state":
                return self._send(200, build_house_state(
                    one("scenario", "routine"), int(one("step", "7"))))
            return self._send(404, {"error": "not found", "path": u.path})
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            return self._send(500, {"error": str(e)})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        try:
            body = self._body()
        except Exception:
            return self._send(400, {"error": "request body must be JSON"})
        try:
            if u.path == "/api/mvp/inference/batch":
                code, obj = run_batch(body)
                return self._send(code, obj)
            if u.path == "/api/mvp/demo/step":
                code, obj = demo_step(body)
                return self._send(code, obj)
            return self._send(404, {"error": "not found", "path": u.path})
        except Exception as e:
            return self._send(500, {"error": str(e)})


if __name__ == "__main__":
    port = int(os.environ.get("MVP_API_PORT", "8138"))
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
