# AI House — Energy Data API and MVP Backend

The backend has two related HTTP services for the two-room smart house:
`api.py` provides the legacy energy-data API and dashboard, while `mvp_api.py`
provides MVP policy-demo, run, and trajectory endpoints. The legacy service
integrates weather data, electricity tariffs, a physics-based heating model,
and a separate machine-learning energy predictor. The policy-demo service
uses the shared simulator and RL policy registry.

Built for the NSCC AI Programming final project (team project; this repository
is the data / environment platform component).

This guide covers the legacy energy-data API and its adjacent MVP routes.
For service ownership and the distinction between the legacy simulator and
the shared simulator policy-demo flow, see [BACKEND.md](BACKEND.md).

## Features

- **Integrated timeline** — hourly outdoor temperature + tariff price +
  per-room energy use (kWh) and cost, cleaned and merged into one response.
- **Physics model** — heat-pump heating with an outdoor-temperature COP curve,
  lighting schedules, and a constant base load per room.
- **Machine learning** — a scikit-learn RandomForest trained on one full year
  of real hourly temperatures predicts per-room hourly energy use; served
  side-by-side with the physics model for comparison.
- **Occupancy simulation (v2.0)** — three occupancy scenarios
  (`routine` / `home` / `travel`), per-room setback when a room is empty, and a
  prototype 15 °C away setpoint. This matches the approved 15 °C MVP safety
  minimum numerically, but does not guarantee that actual indoor temperatures
  stay above the minimum in every occupancy scenario. These legacy API
  occupancy schedules do not match the approved training profiles in
  `MVP_REQUIREMENTS.md` section 3.
- **Environment contract** — versioned observation schema (`obs-v1`), typed
  command validation (`set_light` / `set_hvac`), hourly playback frames with
  indoor-temperature dynamics and thermostat deadband, and a full-year
  8,760-step evaluation with monthly reports and a 0–100 comfort score.
- **Dashboard** — a single-page web dashboard (summary cards, ML cards, hourly
  chart, per-room table, live control recommendations).

## Architecture

```
Open-Meteo API ──► weather cache ──┐
NS Power tariffs ─► RatePlan classes┤
                                   ├─► api.py (stdlib HTTP server)
Physics model (COP, occupancy) ────┤     ├─ /            dashboard.html
ML model (model.pkl, loaded only) ─┘     └─ /api/v1/*    REST endpoints

train_model.py ──► dataset.csv + model.pkl + metrics.json
```

- `api.py` — the whole server. Python standard library only
  (`http.server`), plus a pickled scikit-learn model loaded at startup.
  Business logic lives in classes and pure functions, separate from the HTTP
  layer.
  - `RatePlan` base class with `StandardPlan`, `TouPlan`, `TodPlan`
    subclasses (tariff logic encapsulated per plan).
  - `EnergyModel` class — loads `model.pkl` once at startup and predicts;
    it never retrains. If `model.pkl` is missing, the server still runs and
    the ML endpoints answer `loaded: false` (graceful degradation).
- `train_model.py` — data preparation, training, evaluation, and model
  persistence (the only place training happens).
- `dashboard.html` — the dashboard page, served by `api.py` at `/`.

## Quick start (fresh machine)

Requires Python 3.11+ and internet access (weather data comes from the
Open-Meteo APIs).

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

# 1) Build the dataset, train the model, write metrics.json + model.pkl
./venv/bin/python train_model.py

# 2) Run the API + dashboard (default port 8137)
./venv/bin/python api.py
# → dashboard:  http://localhost:8137/
# → health:     http://localhost:8137/health
```

The port can be changed with the `AI_HOUSE_PORT` environment variable.
`model.pkl` is intentionally **not** committed to git — regenerate it any
time with `train_model.py`. `dataset.csv` (the prepared training data) **is**
committed, so the dataset can be inspected without re-running the pipeline.

## API endpoints

All endpoints return JSON. Invalid `plan` / `date` / `scenario` values are
rejected with HTTP 400 and a descriptive error message.

| Method & path | Description |
|---|---|
| `GET /` or `/dashboard` | Web dashboard |
| `GET /health` | Service status, API version, environment version |
| `GET /api/v1/rooms` (alias `/api/v1/zones`) | Rooms, devices, plans, scenario list |
| `GET /api/v1/scenarios` | Occupancy scenario definitions (Team Scope v1.1 App. D) |
| `GET /api/v1/weather/current` | Current outdoor temperature |
| `GET /api/v1/weather/forecast?hours=24` | Hourly forecast |
| `GET /api/v1/weather/history?days=30` | Past measured temperatures |
| `GET /api/v1/price?plan=tou&at=2026-12-07T08:00` | Price & tariff period at a moment |
| `GET /api/v1/timeline?date=2026-12-07&plan=tou&scenario=routine` | **Integrated data** — hourly temperature + price + per-room kWh + cost + occupancy |
| `GET /api/v1/observation?date=&hour=&plan=&scenario=` | One simulation step in the `obs-v1` schema (§3.2) |
| `GET /api/v1/trajectory?date=&plan=&scenario=` | 24 hourly PlaybackFrames with indoor-temp dynamics (§6) |
| `POST /api/v1/commands` | Validate & apply typed commands for one step (§3.5) |
| `GET /api/v1/decisions` | Log of accepted / rejected command decisions |
| `GET /api/v1/evaluation/year?year=2025&plan=tou&scenario=routine` | Full-year 8,760-step evaluation: 12 monthly reports + annual summary (§5) |
| `GET /api/v1/control?plan=tou` | Rule-based control recommendations (pre-heat / setback / hold) with savings estimate |
| `GET /api/v1/model` | ML model metadata + test-set metrics |
| `GET /api/v1/predict?date=2026-12-07&plan=tou` | ML prediction vs physics model, hourly and totals |
| `GET /api/mvp/policy-demo/policies` | Evaluation baseline and PPO policy versions, including availability |
| `GET /api/mvp/policy-demo/scenarios` | Approved simulator occupancy profiles available for policy playback |
| `POST /api/mvp/policy-demo/run` | Deterministically replay one selected evaluation policy in the authoritative simulator |
| `GET /api/mvp/runs` | List MLflow runs or retrieve a run with bounded metric history |
| `GET /api/mvp/runs/trajectory?runId=&from=&count=` | Retrieve a saved evaluation trajectory page |

Tariff plans: `standard`, `tou` (Time-of-Use pilot), `tod` (Time-of-Day).
Scenarios: `routine`, `home`, `travel` (default `routine`).

## MVP policy-demo API

The policy demo is a separate, versioned contract from the legacy `/api/v1/*`
data simulator and the original `/api/mvp/demo/run`. It runs the evaluation
baseline (`rule-based-baseline-v1`) or the configured PPO checkpoint
(`ppo-training-001` through `ppo-training-004`) through the shared
`Backend/simulator` environment used by evaluation. The policy registry maps
those version IDs to their versioned local model paths; the registered models
are loaded once per backend process when first needed. A missing or
unloadable checkpoint is reported as unavailable; it never silently falls back
to the baseline.

`GET /api/mvp/policy-demo/policies` returns `{ "policies": [...] }`; each policy
has `policyVersion`, `label`, `description`, and `available`, with
`unavailableReason` when it cannot be selected. `GET
/api/mvp/policy-demo/scenarios` returns the simulator's approved
`working_weekday`, `weekend`, and `stay_at_home` profiles.

To run this backend locally, install the RL Agent requirements from the
repository root:

```bash
cd Backend/RL_Agent
../../.venv/bin/python -m pip install -r requirements.txt
```

Then start it from `Backend/API` with the repository root on `PYTHONPATH` so
the evaluation runner can be imported:

```bash
PYTHONPATH=../.. ../../.venv/bin/python mvp_api.py
```

`POST /api/mvp/policy-demo/run` accepts JSON:

```json
{
  "policyVersion": "ppo-training-004",
  "scenario": "working_weekday",
  "seed": 42,
  "from": 0,
  "count": 24,
  "startDate": "2026-01-15"
}
```

`from` defaults to 0; `count` defaults to 24 and is limited to 1–168. The
response uses `evaluation-trajectory-v1`, including the recorded observation,
decision, before/after state, reward, energy/cost when available, scorecard,
and paging metadata. Pages are stateless and deterministic: the backend
replays the selected policy from the seeded initial state and returns the
requested window. `startDate`, when supplied, sets the initial UTC calendar
date at 07:00; this environment uses its configured fixed weather and tariff,
not live data. The seed is recorded and passed to the simulator.

Requests are UTF-8 JSON. Invalid request fields return HTTP 400, an unsupported
policy/scenario or missing run trajectory returns 404, an unavailable PPO model
returns 503, and simulator/inference failures return HTTP 500. Older MLflow
records without a saved trajectory must be evaluated again; the backend will
not reconstruct a supposedly historical trace using a potentially different
checkpoint. Errors use
`{ "error": "<description>" }`; a failed transition is never returned as a
successful step.

The MLflow database stores run metadata, not local artifact files. The
trajectory artifact must remain available in the MLflow artifact store as well
as the database; a database-only archive cannot restore trajectories.

The training API defaults to `Backend/RL_Agent/reports/mlflow.db` and can be
overridden with `MLFLOW_DB_PATH`. `GET /api/mvp/runs` exposes MLflow run
metadata and bounded metric history. `GET /api/mvp/runs/trajectory` retrieves
recorded evaluation artifacts in pages; it does not recompute a historical
trajectory using a possibly different model.

### Commands example (§3.5)

```bash
curl -X POST http://localhost:8137/api/v1/commands \
  -H 'Content-Type: application/json' \
  -d '{"date": "2026-12-07", "hour": 20, "plan": "tou",
       "commands": [{"type": "set_hvac", "room": "bedroom", "mode": "heat", "targetC": 19.0},
                    {"type": "set_light", "room": "living", "on": true}]}'
```

Commands are strictly typed: `set_light` (`room`, boolean `on`) and
`set_hvac` (`room`, `mode` ∈ `off|heat|cool|auto`). Active HVAC modes require
`targetC` from 16–28 °C in 0.5 °C increments; `off` commands must omit it.
Unknown rooms, modes, missing or extra targets, and invalid setpoints are **rejected**
with a structured 400 error — never silently coerced — and every decision
(accepted or rejected) is recorded in the decision log. If any command is
invalid, the whole command list is rejected before simulation; none are applied
and no simulator step is produced.

## Machine learning

| | |
|---|---|
| Task | Predict one room's energy use for one hour (kWh) |
| Data | Open-Meteo Archive: one year of **measured** hourly temperatures for Halifax, NS (2025-12-07 – 2026-12-06), combined with the tariff table and the physics model |
| Dataset | **17,520 rows** (8,760 hours × 2 rooms), missing values dropped, saved as `dataset.csv` |
| Features (9) | `outdoor_c`, `hour`, `month`, `weekday`, `price_cents`, `is_peak`, `zone_loss_kw_per_c`, `setpoint_c` (occupancy-effective), `light_kw` |
| Model | `RandomForestRegressor`, 200 trees (scikit-learn) |
| Split | train / test 80 / 20, seed 42 (14,016 / 3,504 rows) |
| Test metrics | **R² 0.9998 · MAE 0.0009 kWh · RMSE 0.0049 kWh** (see `metrics.json`) |

A note on the near-perfect score, stated honestly: the training target is
generated by the deterministic physics model, so the forest is learning a
known function of its own features — a very high R² is expected. The point of
the ML component is the complete, working pipeline (prepare → train →
evaluate → persist → load-and-serve), and a model that can later be retrained
on real metered data (e.g. utility Green Button exports) without changing the
serving code. In the app, the model is loaded from `model.pkl` at startup
only — `/api/v1/predict` returns ML and physics values side by side.

## Alignment with the team spec (Smart House Team Scope & Delivery Plan v1.1)

This API documents prototype behavior. Where its occupancy schedules differ
from the approved profiles in `MVP_REQUIREMENTS.md` section 3, the MVP
requirements are authoritative and the API remains to be aligned:

- **§1 / §3.5 — two rooms**: `living` and `bedroom` only.
- **Appendix D — occupancy**: occupancy is environment state, not a policy
  action. Scenarios: weekday routine with 09:00–17:00 workday absence,
  home-all-day, and extended travel are legacy API scenarios and are not the
  approved training profiles. The prototype applies a −2 °C setback to empty
  rooms and uses a 15 °C away setpoint. The 15 °C value matches the approved
  minimum numerically, but the prototype does not guarantee that actual indoor
  temperatures stay above it across all scenarios. Lights turn on only in
  occupied rooms.
- **§3.2 — observation schema `obs-v1`**: context (hour, day of year, season,
  outdoor temp), price, per-room state, occupancy. Comfort score and cost are
  deliberately **not** exposed to the policy.
- **§3.5 — typed commands** with strict validation and a decision log.
- **§6 — PlaybackFrame trajectory**: indoor temperature follows first-order
  dynamics toward the outdoors each step and is pulled toward the target
  while the HVAC runs; the thermostat uses a ±0.5 °C deadband; HVAC start
  counts are tracked per room.
- **§5 — evaluation**: a full year is 8,760 hourly steps. Monthly reports
  split lighting / heating / cooling kWh, energy cost, the $20.08 fixed
  monthly charge, bill total, mean comfort score (0–100, comfort band
  20–23 °C), and HVAC starts. The built-in policy is the rule-based baseline
  `rule-based-baseline-v1`, seed 42, environment version
  `smart-house-env-v1.1`, scoring version `score-v1`.

## Data sources

- **Weather** — [Open-Meteo](https://open-meteo.com/) forecast and archive
  APIs, Halifax, NS (44.6488, −63.5752), cached for 30 minutes.
- **Electricity tariffs** — Nova Scotia Power official residential rates,
  effective 2026-05-01: standard 19.128 ¢/kWh; TOU pilot winter peak
  37.321 ¢/kWh; TOD off-peak (overnight) 12.436 ¢/kWh; base charge
  $20.08/month.

## Repository layout

```
api.py            server: data integration, physics, simulation, ML serving
train_model.py    dataset build + training + evaluation (writes model.pkl)
dashboard.html    dashboard page served at /
dataset.csv       prepared training dataset (17,520 rows)
metrics.json      model metadata + test-set metrics
requirements.txt  scikit-learn
docs/EXPLANATION-KO.md   Korean explainer: how the ML and the simulation work
```

## License

MIT — see `LICENSE`. Copyright (c) 2026 Seungjae Song.
