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
from urllib.parse import parse_qs
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import api as core

# --------------------------------------------------------------------------
# Deterministic demo data (MVP section 8: valid seeded states)
# --------------------------------------------------------------------------

DEMO_DATE = date(2026, 1, 15)          # same date as the section 3 example
DEMO_SEED = 42
POLICY_VERSION = "rule-baseline-mvp-001"
TIME_STEP_MINUTES = 60
MAX_RUN_STEPS = 168                    # one week of hourly steps per run

# The baseline policy's away target. core.AWAY_HEAT_C (15 C) is the
# simulator's Appendix D freeze-protection envelope, but the shared command
# validator only accepts setpoints inside core.SETPOINT_RANGE (16-28 C), so
# a 15 C command was rejected at every away step. The policy therefore
# requests the validator minimum. Which number should ultimately move -
# the away floor or the validator minimum - is an open team decision
# (MVP_REQUIREMENTS.md section 10, items 3 and 5) for the training team.
AWAY_TARGET_C = max(core.AWAY_HEAT_C, core.SETPOINT_RANGE[0])

# Fixed monthly base charge of the tariff plan (api.py PLANS), reported
# separately in every run summary so energy cost and bill total are never
# conflated.
FIXED_MONTHLY_CHARGE_CAD = core.PLANS["tou"]["base_monthly_cad"]

DEMO_NOTICE = "Demo data: simulated by the seeded simulator (section 8); " \
              "not live sensor data."

# What the seed controls (also reported in every demo-run response):
#   - start date: 2026-01-01 + (seed mod 28) days  (seed 42 -> 2026-01-15),
#     unless the request gives an explicit startDate, which wins
#   - weather: the outdoor-temperature profile of every simulated date
#   - occupancy is NOT randomised: it stays scenario-defined (team spec
#     Appendix D). The seed only reaches occupancy indirectly, because a
#     different start date can be a weekday or a weekend.
SEED_EFFECTS = {
    "startDate": "explicit 'startDate' when provided, else "
                 "2026-01-01 + (seed mod 28) days",
    "weather": "seeded outdoor-temperature profile per date",
    "occupancy": "scenario-defined (Appendix D); the seed affects it only "
                 "indirectly through the start date's weekday/weekend",
}

_MONTH_BASE_C = {1: -6.0, 2: -5.0, 3: -1.0, 4: 4.0, 5: 9.0, 6: 14.0,
                 7: 18.0, 8: 18.0, 9: 13.0, 10: 8.0, 11: 3.0, 12: -2.0}


def seeded_start_date(seed):
    """Deterministic run start date for a seed (seed 42 -> 2026-01-15)."""
    from datetime import timedelta
    return date(2026, 1, 1) + timedelta(days=int(seed) % 28)


def seeded_temps(seed, d):
    """Deterministic outdoor temperatures for one date, {hour: tempC}.

    Seasonal base + daily curve + a per-(seed, date) jitter from a local
    PRNG. No network access, so every (seed, date) reproduces exactly.
    """
    import random
    rng = random.Random(int(seed) * 1000003 + d.toordinal())
    base = _MONTH_BASE_C[d.month] + rng.uniform(-2.0, 2.0)
    out = {}
    for h in range(24):
        curve = 2.5 * math.sin((h - 9) / 24.0 * 2 * math.pi)
        out[h] = round(base + curve + rng.uniform(-0.8, 0.8), 2)
    return out


def demo_temps():
    """Temperatures for the default demo (seed 42 on the demo date)."""
    return seeded_temps(DEMO_SEED, DEMO_DATE)


def resolve_day(seed=DEMO_SEED, start_date=None):
    """The calendar date a state/run refers to.

    An explicit start date (a `datetime.date` or a 'YYYY-MM-DD' string)
    wins - that is how a caller selects a season. Otherwise the date is
    derived from the seed. Raises ValueError on a malformed string.
    """
    if start_date is None:
        return seeded_start_date(seed)
    if isinstance(start_date, date):
        return start_date
    try:
        return date.fromisoformat(str(start_date))
    except ValueError:
        raise ValueError("invalid startDate '%s' - use YYYY-MM-DD"
                         % (start_date,))


def _frames(scenario, d=DEMO_DATE, temps=None, overrides=None,
            initial_t_in=None):
    frames, _ = core.simulate_day(d, "tou", scenario,
                                  temps=temps if temps is not None
                                  else demo_temps(),
                                  overrides=overrides,
                                  initial_t_in=initial_t_in)
    return frames


# --------------------------------------------------------------------------
# Section 3 - house-state-v1
# --------------------------------------------------------------------------

def _state_from_frame(d, step_index, frame):
    """house-state-v1 for one simulator frame (step_index may exceed 23 in
    a multi-day run; the timestamp carries the real date and hour)."""
    hour = frame["step"]
    dt = datetime(d.year, d.month, d.day, hour)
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
            "step": step_index,
            "timestamp": "%sT%02d:00:00-04:00" % (d.isoformat(), hour),
            "timeZone": "America/Halifax",
            "timeStepMinutes": TIME_STEP_MINUTES,
            "outdoorTempC": frame["outdoorTempC"],
        },
        "electricity": {"pricePerKwh": round(cents / 100.0, 5),
                        "currency": "CAD"},
        "household": {"anyoneHome": frame["occupancy"]["anyoneHome"]},
        "rooms": rooms,
    }


def build_house_state(scenario, step, seed=DEMO_SEED, start_date=None):
    """Build one house-state-v1 object from the simulator frame at `step`.

    The day simulated is resolve_day(seed, start_date): with the defaults
    (seed 42, no start date) this is exactly the section 3 example day,
    2026-01-15, as before.
    """
    if scenario not in core.SCENARIOS:
        raise ValueError("unknown scenario '%s' - valid: %s"
                         % (scenario, ", ".join(sorted(core.SCENARIOS))))
    if not isinstance(step, int) or not (0 <= step <= 23):
        raise ValueError("step must be an integer 0-23")
    d = resolve_day(seed, start_date)
    frames = _frames(scenario, d=d, temps=seeded_temps(seed, d))
    return _state_from_frame(d, step, frames[step])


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
    step = int(state["simulation"]["timestamp"][11:13])  # hour of day
    anyone = state["household"]["anyoneHome"]
    requested = {}
    commands = []
    reasons = []
    for zid, room in state["rooms"].items():
        zone = next(z for z in core.ZONES if z["id"] == zid)
        if room["occupied"]:
            target = core.zone_setpoint(zone, step)
            reasons.append("%s occupied: hold %.0f C" % (zid, target))
        elif anyone:
            target = core.zone_setpoint(zone, step) - core.UNOCC_SETBACK_C
            reasons.append("%s empty: %.0f C setback" % (zid, target))
        else:
            target = AWAY_TARGET_C
            reasons.append("%s: house empty, away floor %.0f C"
                           % (zid, target))
        indoor = room["indoorTempC"]
        if indoor < target - 0.5:
            mode = "heat"
        elif indoor > target + 0.5:
            mode = "cool"
        else:
            mode = room["hvac"]["mode"] if room["hvac"]["running"] else "off"
        light_on = bool(room["occupied"] and step in zone["light_hours"])
        requested[zid] = {"lightOn": light_on, "hvacMode": mode}
        if mode != "off":
            requested[zid]["targetC"] = target
        if light_on != room["lightOn"]:
            commands.append({"type": "set_light", "room": zid,
                             "on": light_on})
        if mode != room["hvac"]["mode"] or (
            mode != "off" and target != room["hvac"]["targetC"]
        ):
            command = {"type": "set_hvac", "room": zid, "mode": mode}
            if mode != "off":
                command["targetC"] = target
            commands.append(command)
    return {"schemaVersion": "policy-decision-v1",
            "policyVersion": POLICY_VERSION,
            "observationSchemaVersion": state["schemaVersion"],
            "deterministic": True,
            "rationale": "; ".join(reasons),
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


def policies():
    """Policy list for a frontend picker: versions and human labels."""
    return [{"policyVersion": POLICY_VERSION,
             "label": "Rule-based baseline (MVP)",
             "deterministic": True,
             "description": "Deterministic rule-based baseline policy: "
                            "occupied rooms hold their setpoint, empty rooms "
                            "in an occupied house take a %.0f C setback, an "
                            "empty house is held at the %.0f C away floor."
                            % (core.UNOCC_SETBACK_C, AWAY_TARGET_C)}]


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

def _outcome(frame):
    """Energy, cost and comfort produced by the simulator for one step.

    These are simulator outcomes for the operator/demo view; they are never
    part of the house-state-v1 observation sent to the policy (section 3).
    """
    return {"energy": frame["energy"], "totalKwh": frame["totalKwh"],
            "costIncrementCad": frame["costIncrement"],
            "comfort": frame["comfort"]}


def _failed_commands(commands, errors):
    """The commands the validator rejected, with the reason for each.

    Lets a caller show exactly which command failed (and why) instead of
    only a list of messages.
    """
    out = []
    if isinstance(commands, list):
        for e in errors:
            i = e.get("index")
            out.append({"index": i,
                        "command": commands[i]
                        if isinstance(i, int) and 0 <= i < len(commands)
                        else None,
                        "message": e.get("message")})
    else:
        out = [{"index": e.get("index"), "command": None,
                "message": e.get("message")} for e in errors]
    return out


def demo_step(body):
    """Apply one decision's commands for one step and return demo-step-v1.

    Commands are validated by the same validator as api.py; invalid commands
    are rejected and recorded in the result, never silently coerced.
    """
    scenario = body.get("scenario", "routine")
    step = body.get("step")
    decision = body.get("decision") or {}
    seed = body.get("seed", DEMO_SEED)
    if not isinstance(seed, int):
        return 400, {"error": "'seed' must be an integer"}
    try:
        d = resolve_day(seed, body.get("startDate"))
        state = build_house_state(scenario, step, seed=seed, start_date=d)
    except ValueError as e:
        return 400, {"error": str(e)}
    temps = seeded_temps(seed, d)
    commands = decision.get("commands")
    per_room, errors = core.validate_commands(commands)
    if errors:
        # Nothing was applied: the next state IS the current state, and the
        # outcome is what the simulator produced for the unmodified step,
        # so a caller always has a state and an outcome to draw.
        frame = _frames(scenario, d=d, temps=temps)[step]
        return 200, {"schemaVersion": "demo-step-v1", "demo": True,
                     "dataNotice": DEMO_NOTICE,
                     "state": state, "decision": decision,
                     "validation": {"status": "rejected", "errors": errors,
                                    "failedCommands":
                                        _failed_commands(commands, errors)},
                     "nextState": state, "outcome": _outcome(frame)}
    overrides = {step: per_room} if per_room else {}
    frame = _frames(scenario, d=d, temps=temps, overrides=overrides)[step]
    return 200, {"schemaVersion": "demo-step-v1", "demo": True,
                 "dataNotice": DEMO_NOTICE,
                 "state": state, "decision": decision,
                 "validation": {"status": "ok", "errors": []},
                 "nextState": _state_from_frame(d, step, frame),
                 "outcome": _outcome(frame)}


def run_loop(body):
    """Run the whole loop for a batch of steps in one call (demo-run-v1).

    Body: {scenario, seed, from, count, startDate?}. Steps are chained:
    each step's decision is computed from the state produced by all
    previous steps' applied commands, its validated commands are applied
    through the simulator before the next step starts, and a day's final
    indoor temperatures carry into the next day across midnight. `from`
    is a step offset from the run's start date; a run is at most
    MAX_RUN_STEPS steps (one week). The start date comes from the
    optional `startDate` (any season) or, without one, from the seed.
    Every step returns its state, decision, validation outcome, resulting
    state, and the simulator outcome (energy, cost, comfort). A rejected
    step applies nothing: its nextState equals its state and its outcome
    is the unmodified step's outcome. The response reports totalSteps
    and done for paging, per-window `totals`, and a whole-window
    `summary` with energy by type and a bill total that includes the
    fixed monthly charge.
    """
    from datetime import timedelta
    scenario = body.get("scenario", "routine")
    if scenario not in core.SCENARIOS:
        return 400, {"error": "unknown scenario '%s' - valid: %s"
                              % (scenario, ", ".join(sorted(core.SCENARIOS)))}
    seed = body.get("seed", DEMO_SEED)
    start = body.get("from", 0)
    count = body.get("count", 24)
    if not isinstance(seed, int) or not isinstance(start, int) \
            or not isinstance(count, int):
        return 400, {"error": "'seed', 'from' and 'count' must be integers"}
    if start < 0 or not (1 <= count <= MAX_RUN_STEPS):
        return 400, {"error": "'from' must be >= 0 and 'count' 1-%d"
                              % MAX_RUN_STEPS}
    try:
        start_date = resolve_day(seed, body.get("startDate"))
    except ValueError as e:
        return 400, {"error": str(e)}
    overrides = {}                      # date -> {hour: per_room}
    initials = {}                       # date -> {room: tempC} at day start
    steps = []
    totals = {"totalKwh": 0.0, "costCad": 0.0}
    energy_by_type = {"lightingKwh": 0.0, "heatingKwh": 0.0,
                      "coolingKwh": 0.0, "baseKwh": 0.0}
    n_ok = n_rejected = 0
    cur_date = None
    for g in range(start, start + count):
        d = start_date + timedelta(days=g // 24)
        hour = g % 24
        temps = seeded_temps(seed, d)
        if d != cur_date:
            if cur_date is not None:
                # Midnight chaining: the previous day's final indoor
                # temperatures become this day's starting temperatures.
                prev = _frames(scenario, d=cur_date,
                               temps=seeded_temps(seed, cur_date),
                               overrides=overrides.get(cur_date, {}),
                               initial_t_in=initials.get(cur_date))
                initials[d] = {zid: prev[23]["rooms"][zid]["indoorTempC"]
                               for zid in core.ROOM_IDS}
            cur_date = d
        day_overrides = overrides.setdefault(d, {})
        frame = _frames(scenario, d=d, temps=temps,
                        overrides=day_overrides,
                        initial_t_in=initials.get(d))[hour]
        state = _state_from_frame(d, g, frame)
        decision = decide(state)
        per_room, errors = core.validate_commands(decision["commands"])
        if errors:
            outcome = _outcome(frame)
            steps.append({"step": g, "state": state, "decision": decision,
                          "validation": {"status": "rejected",
                                         "errors": errors,
                                         "failedCommands": _failed_commands(
                                             decision["commands"], errors)},
                          "nextState": state, "outcome": outcome})
            n_rejected += 1
        else:
            if per_room:
                day_overrides[hour] = per_room
                frame = _frames(scenario, d=d, temps=temps,
                                overrides=day_overrides,
                                initial_t_in=initials.get(d))[hour]
            outcome = _outcome(frame)
            steps.append({"step": g, "state": state, "decision": decision,
                          "validation": {"status": "ok", "errors": []},
                          "nextState": _state_from_frame(d, g, frame),
                          "outcome": outcome})
            n_ok += 1
        totals["totalKwh"] += outcome["totalKwh"]
        totals["costCad"] += outcome["costIncrementCad"]
        for k in ("lightingKwh", "heatingKwh", "coolingKwh"):
            energy_by_type[k] += outcome["energy"][k]
        # The simulator's per-zone always-on base load is part of
        # totalKwh but belongs to none of the three typed buckets;
        # report it separately so the breakdown sums to the total.
        energy_by_type["baseKwh"] += outcome["totalKwh"] \
            - sum(outcome["energy"].values())
    totals = {k: round(v, 4) for k, v in totals.items()}
    summary = {
        "stepsOk": n_ok,
        "stepsRejected": n_rejected,
        "energyByTypeKwh": {k: round(v, 4)
                            for k, v in energy_by_type.items()},
        "totalKwh": totals["totalKwh"],
        "energyCostCad": totals["costCad"],
        "fixedMonthlyChargeCad": FIXED_MONTHLY_CHARGE_CAD,
        "fixedChargeIncluded": True,
        "totalCostCad": round(totals["costCad"]
                              + FIXED_MONTHLY_CHARGE_CAD, 4),
    }
    return 200, {"schemaVersion": "demo-run-v1", "demo": True,
                 "dataNotice": DEMO_NOTICE,
                 "scenario": scenario,
                 "seed": seed, "seedEffects": SEED_EFFECTS,
                 "startDate": start_date.isoformat(),
                 "startDateSource": "request" if body.get("startDate")
                                      else "seed",
                 "from": start, "count": count,
                 "totalSteps": MAX_RUN_STEPS,
                 "done": start + count >= MAX_RUN_STEPS,
                 "policyVersion": POLICY_VERSION,
                 "totals": totals, "summary": summary, "steps": steps}



# --------------------------------------------------------------------------
# Training runs - local MLflow (team decision 2026-12-11: MLflow stays
# local; Priscilla's training page reads runs/metrics through this API)
# --------------------------------------------------------------------------

# Victor's training configs (Backend/RL_Agent/configs/ppo_training.yaml)
# set mlflow.tracking_uri to "sqlite:///./reports/mlflow.db". The "./" is
# the folder the training CLI is launched from (Backend/RL_Agent), so the
# database lands at Backend/RL_Agent/reports/mlflow.db. Set the
# MLFLOW_DB_PATH environment variable when the file lives elsewhere.
_REPO_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
MLFLOW_DB_PATH = os.environ.get(
    "MLFLOW_DB_PATH",
    os.path.join(_REPO_ROOT, "Backend", "RL_Agent", "reports", "mlflow.db"))


# The training team shares the database zipped (the file is large). When a zip sits
# next to the database, unpack it at startup so nobody has to do it by hand.
MLFLOW_ZIP_PATH = os.environ.get(
    "MLFLOW_ZIP_PATH",
    os.path.join(os.path.dirname(MLFLOW_DB_PATH), "mlflow.zip"))


def unpack_mlflow_zip():
    """Unpack MLFLOW_ZIP_PATH to MLFLOW_DB_PATH when the database is missing
    or the zip is newer than it. Returns a one-line status for the startup
    log. Never raises: a bad zip must not stop the rest of the API."""
    import shutil
    import sqlite3
    import zipfile
    if not os.path.isfile(MLFLOW_ZIP_PATH):
        return "no zip at %s" % MLFLOW_ZIP_PATH
    if os.path.isfile(MLFLOW_DB_PATH) and \
            os.path.getmtime(MLFLOW_DB_PATH) >= os.path.getmtime(MLFLOW_ZIP_PATH):
        return "database is up to date with %s" % MLFLOW_ZIP_PATH
    tmp = MLFLOW_DB_PATH + ".unpacking"
    try:
        with zipfile.ZipFile(MLFLOW_ZIP_PATH) as z:
            names = [n for n in z.namelist() if n.endswith(".db")]
            if not names:
                return "no .db file inside %s" % MLFLOW_ZIP_PATH
            os.makedirs(os.path.dirname(MLFLOW_DB_PATH), exist_ok=True)
            with z.open(names[0]) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
        # Only replace the old database once the new one opens as a real one.
        con = sqlite3.connect("file:%s?mode=ro" % tmp, uri=True)
        runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        con.close()
        os.replace(tmp, MLFLOW_DB_PATH)
        return "unpacked %s: %d runs" % (MLFLOW_ZIP_PATH, runs)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return "could not unpack %s: %s" % (MLFLOW_ZIP_PATH, e)


def _mlflow_source():
    """Describe the local MLflow store this API reads (never raises)."""
    return {"type": "mlflow-sqlite", "path": MLFLOW_DB_PATH,
            "available": os.path.isfile(MLFLOW_DB_PATH)}


def _iso_from_ms(ms):
    """MLflow epoch milliseconds -> ISO 8601 (UTC), or None."""
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0,
                                  tz=timezone.utc).isoformat()


def _run_shape(run_id, name, status, experiment, start_ms, end_ms,
               tags, params, metrics):
    """The one run shape both readers produce (camelCase, like the rest
    of this API). `metrics` holds each metric's LATEST value."""
    return {"runId": run_id, "name": name, "status": status,
            "experiment": experiment,
            "startTime": _iso_from_ms(start_ms),
            "endTime": _iso_from_ms(end_ms),
            "tags": tags, "params": params, "metrics": metrics}


def _runs_via_client():
    """Run list through MLflow's own client (the preferred reader)."""
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri="sqlite:///" + MLFLOW_DB_PATH)
    out = []
    for exp in client.search_experiments():
        for run in client.search_runs([exp.experiment_id],
                                      max_results=500):
            out.append(_run_shape(
                run.info.run_id, run.info.run_name, run.info.status,
                exp.name, run.info.start_time, run.info.end_time,
                dict(run.data.tags), dict(run.data.params),
                dict(run.data.metrics)))
    out.sort(key=lambda r: r["startTime"] or "", reverse=True)
    return out


def _runs_via_sqlite():
    """Run list from direct stdlib reads of the MLflow schema.

    Fallback for API environments without the mlflow package. Only the
    stable tables are used: experiments / runs / tags / params /
    latest_metrics, joined on run_uuid.
    """
    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % MLFLOW_DB_PATH, uri=True)
    try:
        con.row_factory = sqlite3.Row
        exp_names = {r["experiment_id"]: r["name"] for r in con.execute(
            "SELECT experiment_id, name FROM experiments")}
        out = []
        for row in con.execute(
                "SELECT * FROM runs WHERE lifecycle_stage = 'active'"):
            rid = row["run_uuid"]

            def kv(table):
                return {r["key"]: r["value"] for r in con.execute(
                    "SELECT key, value FROM %s WHERE run_uuid = ?"
                    % table, (rid,))}

            out.append(_run_shape(
                rid, row["name"], row["status"],
                exp_names.get(row["experiment_id"]),
                row["start_time"], row["end_time"],
                kv("tags"), kv("params"), kv("latest_metrics")))
        out.sort(key=lambda r: r["startTime"] or "", reverse=True)
        return out
    finally:
        con.close()


def _read_runs():
    """(runs, reader-name): MLflow client first, sqlite fallback."""
    try:
        return _runs_via_client(), "mlflow-client"
    except Exception:
        return _runs_via_sqlite(), "sqlite"


def _history_via_client(run_id):
    """{metricKey: [{step, value, timestamp}, ...]} via the client."""
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri="sqlite:///" + MLFLOW_DB_PATH)
    run = client.get_run(run_id)
    if run is None:
        return None
    history = {}
    for key in run.data.metrics:
        points = client.get_metric_history(run_id, key)
        history[key] = [{"step": p.step, "value": p.value,
                         "timestamp": _iso_from_ms(p.timestamp)}
                        for p in points]
    return history


def _history_via_sqlite(run_id, max_points=None):
    """Read metric history via sqlite, optionally averaging into bounded buckets."""
    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % MLFLOW_DB_PATH, uri=True)
    try:
        con.row_factory = sqlite3.Row
        found = con.execute(
            "SELECT 1 FROM runs WHERE run_uuid = ?",
            (run_id,)).fetchone()
        if not found:
            return None
        history = {}
        if max_points:
            rows = con.execute(
                """
                WITH ordered AS (
                    SELECT key, value, step, timestamp,
                           ROW_NUMBER() OVER (
                               PARTITION BY key
                               ORDER BY step, timestamp, value
                           ) - 1 AS point_index,
                           COUNT(*) OVER (PARTITION BY key) AS point_count
                    FROM metrics
                    WHERE run_uuid = ?
                ), bucketed AS (
                    SELECT key,
                           CAST(point_index * ? / point_count AS INTEGER) AS bucket,
                           AVG(value) AS value,
                           MAX(step) AS step,
                           MAX(timestamp) AS timestamp
                    FROM ordered
                    GROUP BY key, bucket
                )
                SELECT key, value, step, timestamp
                FROM bucketed
                ORDER BY key, bucket
                """,
                (run_id, max_points),
            )
            for row in rows:
                history.setdefault(row["key"], []).append(
                    {
                        "step": row["step"],
                        "value": row["value"],
                        "timestamp": _iso_from_ms(row["timestamp"]),
                    }
                )
            return history

        for r in con.execute(
                "SELECT key, value, step, timestamp FROM metrics "
                "WHERE run_uuid = ? ORDER BY key, step, timestamp",
                (run_id,)):
            history.setdefault(r["key"], []).append(
                {"step": r["step"], "value": r["value"],
                 "timestamp": _iso_from_ms(r["timestamp"])})
        return history
    finally:
        con.close()


def _trajectory_from_mlflow(run_id):
    """Download a run's evaluation trajectory from its MLflow artifacts."""
    import mlflow.artifacts
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri="sqlite:///" + MLFLOW_DB_PATH)
    artifact_uri = client.get_run(run_id).info.artifact_uri
    parsed_uri = urllib.parse.urlparse(artifact_uri)
    if parsed_uri.scheme == "file" and parsed_uri.netloc in ("", "localhost"):
        artifact_path = urllib.parse.unquote(parsed_uri.path)
        if not os.path.isabs(artifact_path):
            artifact_path = os.path.join(_REPO_ROOT, artifact_path)
        artifact_uri = urllib.parse.urlunparse(
            (
                "file",
                "",
                urllib.parse.quote(os.path.abspath(artifact_path)),
                "",
                "",
                "",
            )
        )

    artifacts = mlflow.artifacts.list_artifacts(artifact_uri=artifact_uri)
    if not any(os.path.basename(artifact.path) == "trajectory.json" for artifact in artifacts):
        return None
    trajectory_uri = urllib.parse.urljoin(
        artifact_uri.rstrip("/") + "/",
        "trajectory.json",
    )
    downloaded_path = mlflow.artifacts.download_artifacts(
        artifact_uri=trajectory_uri
    )
    with open(downloaded_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_type(run):
    """A run's type from its tags: the runType tag the training and
    evaluation loggers set, or 'evaluation' for runs carrying an
    evaluation tag. Older evaluation runs are recognized by their name."""
    tags = run.get("tags") or {}
    for key in ("runType", "runtype", "run_type", "type"):
        if tags.get(key):
            return str(tags[key]).lower()
    if "evaluation" in tags:
        return "evaluation"
    name = run.get("name")
    if isinstance(name, str) and name.lower().startswith("evaluation-"):
        return "evaluation"
    return None


def training_runs(runtype=None):
    """training-runs-v1: every run in the local MLflow store, newest
    first, with tags, params and each metric's latest value.

    Before the first training run (or if the database is not there yet)
    this returns an empty list with source.available = false — the
    training page renders an empty state instead of hitting an error.
    """
    src = _mlflow_source()
    if not src["available"]:
        return {"schemaVersion": "runs-v1", "source": src,
                "runs": []}
    runs, reader = _read_runs()
    if runtype:
        runs = [r for r in runs if _run_type(r) == runtype.lower()]
    src["reader"] = reader
    return {"schemaVersion": "runs-v1", "source": src,
            "runs": runs}


def _downsample(points, max_points):
    """Average a long metric history down to at most `max_points` points.

    Per-step metrics reach hundreds of thousands of points (about 100 MB
    for one training run), far more than a chart can draw. Each bucket
    keeps its mean value and its last step/timestamp.
    """
    n = len(points)
    if not max_points or n <= max_points:
        return points
    out = []
    for i in range(max_points):
        chunk = points[i * n // max_points:(i + 1) * n // max_points]
        if not chunk:
            continue
        out.append({"step": chunk[-1]["step"],
                    "value": sum(p["value"] for p in chunk) / len(chunk),
                    "timestamp": chunk[-1]["timestamp"]})
    return out


def training_run_detail(run_id, max_points=None):
    """training-run-v1 for one run: info plus full metric histories for
    charting. Returns (code, obj) like run_batch/demo_step: 404 with an
    error object when the run id is unknown."""
    src = _mlflow_source()
    if not src["available"]:
        return 404, {"error": "no local MLflow store found",
                     "source": src}
    runs, _reader = _read_runs()
    run = next((r for r in runs if r["runId"] == run_id), None)
    if run is None:
        return 404, {"error": "unknown run '%s'" % run_id}
    if max_points:
        try:
            history = _history_via_sqlite(run_id, max_points)
        except Exception:
            try:
                history = _history_via_client(run_id)
            except Exception:
                history = _history_via_sqlite(run_id)
            if history is not None:
                history = {
                    key: _downsample(points, max_points)
                    for key, points in history.items()
                }
    else:
        try:
            history = _history_via_client(run_id)
        except Exception:
            history = _history_via_sqlite(run_id)
    if history is None:
        return 404, {"error": "unknown run '%s'" % run_id}
    return 200, {"schemaVersion": "run-v1", "source": src,
                 "run": run, "history": history}


MAX_TRAJECTORY_BATCH = 168


def evaluation_trajectory(run_id, from_step=0, count=24):
    """Return one bounded window of a recorded evaluation trajectory."""
    if isinstance(from_step, bool) or not isinstance(from_step, int) or from_step < 0:
        return 400, {"error": "'from' must be a non-negative integer"}
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not 1 <= count <= MAX_TRAJECTORY_BATCH
    ):
        return 400, {
            "error": "'count' must be an integer from 1 to %d"
            % MAX_TRAJECTORY_BATCH
        }

    source = _mlflow_source()
    if not source["available"]:
        return 404, {"error": "no local MLflow store found", "source": source}
    runs, _reader = _read_runs()
    run = next((item for item in runs if item["runId"] == run_id), None)
    if run is None:
        return 404, {"error": "unknown run '%s'" % run_id}
    if _run_type(run) != "evaluation":
        return 404, {"error": "run '%s' is not an evaluation run" % run_id}

    trajectory = _trajectory_from_mlflow(run_id)
    if trajectory is None:
        return 404, {
            "error": (
                "run '%s' has no archived evaluation trajectory; "
                "re-run the evaluation to record one"
            )
            % run_id
        }
    if (
        not isinstance(trajectory, dict)
        or trajectory.get("schemaVersion") != "evaluation-trajectory-v1"
        or not isinstance(trajectory.get("steps"), list)
        or not isinstance(trajectory.get("policyVersion"), str)
        or not isinstance(trajectory.get("scenario"), str)
        or isinstance(trajectory.get("seed"), bool)
        or not isinstance(trajectory.get("seed"), int)
        or not isinstance(trajectory.get("scorecard"), dict)
    ):
        raise RuntimeError("evaluation trajectory artifact has an invalid shape")

    steps = trajectory["steps"]
    total_steps = len(steps)
    next_step = min(from_step + count, total_steps)
    return 200, {
        "schemaVersion": trajectory["schemaVersion"],
        "policyVersion": trajectory["policyVersion"],
        "scenario": trajectory["scenario"],
        "seed": trajectory["seed"],
        "scorecard": trajectory["scorecard"],
        "fromStep": from_step,
        "nextStep": next_step,
        "totalSteps": total_steps,
        "done": next_step >= total_steps,
        "dataNotice": (
            "Recorded evaluation trajectory. Playback shows saved states "
            "and decisions; it does not rerun the policy."
        ),
        "steps": steps[from_step:next_step],
    }


POLICY_DEMO_SCENARIOS = (
    {
        "id": "working_weekday",
        "name": "Working weekday",
        "description": "Approved working-weekday occupancy and activity profile.",
    },
    {
        "id": "weekend",
        "name": "Weekend",
        "description": "Approved weekend occupancy and activity profile.",
    },
    {
        "id": "stay_at_home",
        "name": "Stay at home",
        "description": "Approved stay-at-home occupancy and activity profile.",
    },
)
POLICY_DEMO_START_DATE = date(2026, 1, 15)
POLICY_DEMO_STEP_HOUR = 7
_POLICY_REGISTRY = None
_POLICY_REGISTRY_LOCK = Lock()


def _policy_registry():
    """Return the process-wide policy registry, loading the PPO once."""
    global _POLICY_REGISTRY
    with _POLICY_REGISTRY_LOCK:
        if _POLICY_REGISTRY is None:
            from rl_agent.interface.policy_registry import EvaluationPolicyRegistry

            _POLICY_REGISTRY = EvaluationPolicyRegistry()
        return _POLICY_REGISTRY


def policy_demo_policies():
    """Policies available to the authoritative simulator demo."""
    return {"policies": _policy_registry().policies()}


def policy_demo_scenarios():
    """Approved simulator occupancy profiles available to the policy demo."""
    return {"scenarios": list(POLICY_DEMO_SCENARIOS)}


def policy_demo_run(body):
    """Replay a selected evaluation policy in the authoritative simulator."""
    from rl_agent.interface.policy_registry import PolicyUnavailableError

    if not isinstance(body, dict):
        return 400, {"error": "request body must be an object"}
    policy_version = body.get("policyVersion")
    if not isinstance(policy_version, str) or not policy_version:
        return 400, {"error": "'policyVersion' is required"}

    scenario = body.get("scenario", "working_weekday")
    if not isinstance(scenario, str):
        return 400, {"error": "'scenario' must be a string"}
    if scenario not in {item["id"] for item in POLICY_DEMO_SCENARIOS}:
        return 404, {"error": "unknown policy-demo scenario '%s'" % scenario}

    seed = body.get("seed", DEMO_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        return 400, {"error": "'seed' must be an integer"}
    from_step = body.get("from", 0)
    if isinstance(from_step, bool) or not isinstance(from_step, int) or from_step < 0:
        return 400, {"error": "'from' must be a non-negative integer"}
    count = body.get("count", 24)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_RUN_STEPS:
        return 400, {
            "error": "'count' must be an integer from 1 to %d" % MAX_RUN_STEPS
        }
    if from_step > MAX_RUN_STEPS:
        return 400, {"error": "'from' must not exceed %d" % MAX_RUN_STEPS}

    start_date_value = body.get("startDate")
    if start_date_value is None:
        start_date = POLICY_DEMO_START_DATE
    elif (
        not isinstance(start_date_value, str)
        or len(start_date_value) != 10
        or start_date_value[4] != "-"
        or start_date_value[7] != "-"
    ):
        return 400, {"error": "'startDate' must use YYYY-MM-DD"}
    else:
        try:
            start_date = date.fromisoformat(start_date_value)
        except ValueError:
            return 400, {"error": "'startDate' must use YYYY-MM-DD"}

    registry = _policy_registry()
    try:
        policy = registry.policy(policy_version)
    except KeyError:
        return 404, {"error": "unsupported policyVersion '%s'" % policy_version}
    except PolicyUnavailableError as exc:
        return 503, {"error": str(exc)}

    from evaluation.runner import run_evaluation
    from rl_agent.train.offline_environment import create_environment

    initial_timestamp = datetime(
        start_date.year,
        start_date.month,
        start_date.day,
        POLICY_DEMO_STEP_HOUR,
        tzinfo=timezone.utc,
    )
    env = create_environment(
        profile=scenario,
        initial_timestamp=initial_timestamp,
        time_zone="UTC",
    )
    try:
        result = run_evaluation(
            env,
            policy,
            policy_version=policy_version,
            scenario=scenario,
            seed=seed,
            max_steps=env.config.max_episode_steps,
        )
    finally:
        env.close()

    total_steps = len(result.decision_trace)
    next_step = min(from_step + count, total_steps)
    return 200, {
        "schemaVersion": "evaluation-trajectory-v1",
        "policyVersion": policy_version,
        "scenario": scenario,
        "seed": seed,
        "scorecard": result.scorecard.as_dict(),
        "fromStep": from_step,
        "nextStep": next_step,
        "totalSteps": total_steps,
        "done": next_step >= total_steps,
        "dataNotice": (
            "Policy demo: recorded from the authoritative simulator with "
            "fixed weather and tariff; not live sensor data."
        ),
        "steps": result.decision_trace[from_step:next_step],
    }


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
                                                    "demo-step-v1",
                                                    "demo-run-v1",
                                                    "evaluation-trajectory-v1",
                                                    "runs-v1", "run-v1"]})
            if u.path == "/api/mvp/policy-demo/policies":
                return self._send(200, policy_demo_policies())
            if u.path == "/api/mvp/policy-demo/scenarios":
                return self._send(200, policy_demo_scenarios())
            if u.path == "/api/mvp/policies":
                return self._send(200, {"policies": policies()})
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
                    one("scenario", "routine"), int(one("step", "7")),
                    seed=int(one("seed", str(DEMO_SEED))),
                    start_date=one("startDate")))
            if u.path == "/api/mvp/runs":
                run_id = one("runId")
                if run_id:
                    code, obj = training_run_detail(
                        run_id, int(one("maxPoints", "0")) or None)
                    return self._send(code, obj)
                return self._send(200, training_runs(one("runtype")))
            if u.path == "/api/mvp/runs/trajectory":
                run_id = one("runId")
                if not run_id:
                    return self._send(400, {"error": "'runId' is required"})
                code, obj = evaluation_trajectory(
                    run_id,
                    int(one("from", "0")),
                    int(one("count", "24")),
                )
                return self._send(code, obj)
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
            if u.path == "/api/mvp/demo/run":
                code, obj = run_loop(body)
                return self._send(code, obj)
            if u.path == "/api/mvp/policy-demo/run":
                code, obj = policy_demo_run(body)
                return self._send(code, obj)
            return self._send(404, {"error": "not found", "path": u.path})
        except Exception as e:
            return self._send(500, {"error": str(e)})


if __name__ == "__main__":
    print("MLflow: " + unpack_mlflow_zip(), flush=True)
    for policy in policy_demo_policies()["policies"]:
        if not policy["available"]:
            print(
                "Policy unavailable: %s (%s)"
                % (policy["policyVersion"], policy["unavailableReason"]),
                flush=True,
            )
    port = int(os.environ.get("MVP_API_PORT", "8138"))
    server = ThreadingHTTPServer(("0.0.0.0", port), H)
    print("Serving on http://localhost:%d" % port, flush=True)
    server.serve_forever()
