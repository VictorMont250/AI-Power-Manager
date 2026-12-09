# Required data

Evaluation can only score what is saved. The formats below are the formats
the project already produces: the data API on main (Seungjae, PR #6) and
the agent interface in the integration contract draft v1 (Victor, PR #8).
If a run does not produce these files, it is not valid.

## Source data (provided by the data API, `Backend/API/`)

`dataset.csv` - one row per room per hour, 17,520 rows, weather year
2025-12-07 to 2026-12-06 (Halifax, Open-Meteo). Columns, exactly:

`outdoor_c, hour, month, weekday, price_cents, is_peak, zone_loss_kw_per_c, setpoint_c, light_kw, zone, kwh`

- `zone` is `living` or `bedroom`
- Plans: `standard` (19.128 cents/kWh), `tou`, `tod`; bills add the
  $20.08/month fixed charge

Endpoints evaluation uses:

- `GET /api/v1/timeline` - hourly timeline for a date
- `GET /api/v1/observation` - observation for the agent (`obs-v1`)
- `GET /api/v1/trajectory` - trajectory of the rule-based baseline for a date
- `GET /api/v1/evaluation/year` - monthly reports and annual summary

## Observation (what the agent sees, contract section 3)

JSON object with fields: `schema_version` ("obs-v1"), `timestamp`,
`context`, `price`, `rooms`, `occupancy`. As a vector it is 21 values in
the fixed order listed in the contract (hour, day of year, month, season,
outdoor temperature, price, then per room: occupied, indoor temperature,
light on, HVAC mode, setpoint, HVAC running, then anyone home, then the
two comfort scores).

## File 1 - run metadata (JSON, one per run)

File name: `<run_id>_summary.json`

Fields:

- `run_id` - unique ID, same ID as in the evaluation manifest
- `policy_type` - fixed | rule_based | trained_agent
- `policy_name` - e.g. `rule-based-baseline-v1` for the API policy
- `agent_version` - checkpoint/version name (trained agent only)
- `code_commit` - git commit hash
- `seed`
- `scenario_id` - ID from `canonical_scenarios.md`
- `api_scenario` - routine | home | travel
- `plan` - standard | tou | tod
- `environment_version` - `smart-house-env-v1.1`
- `scoring_version` - `score-v1`
- `start_time`, `end_time` - simulated time range
- `time_step_minutes` - 60

## File 2 - trajectory (JSON, one per run)

File name: `<run_id>_trajectory.json`

Use the data API's trajectory format, so every policy is scored the same
way. Top-level fields: `schema_version` ("trajectory-v1"),
`environment_version`, `date` (or period), `plan`, `scenario`, `policy`,
`seed`, `hvac_starts`, `frames`.

Each frame:

| Field | Meaning |
|---|---|
| step | Step number |
| timestamp | Simulated date/time of the step |
| outdoorTempC | Outdoor temperature |
| rooms.living / rooms.bedroom | indoorTempC, lightOn, requestedHvacMode, targetC, hvacRunning |
| energy | lightingKwh, heatingKwh, coolingKwh |
| costIncrement | Cost added at this step |
| comfort | living / bedroom comfort score (0-100) |
| occupancy | anyoneHome, and occupied per room |
| totalKwh | Total energy at this step |

Note: the API trajectory uses camelCase field names (`outdoorTempC`,
`totalKwh`). Keep them exactly as the API produces them - do not rename.

## Agent commands (contract section 4)

Save the agent's commands with the run: a JSON array of command objects.
Only these two types:

```json
{"type": "set_light", "room": "living", "on": true}
{"type": "set_hvac", "room": "living", "mode": "heat", "targetC": 21}
```

- `room` is `living` or `bedroom`; `mode` is off / heat / cool / auto
- `targetC` must be inside the setpoint range 16-28 C
- Commands the backend rejected as invalid must be saved too - they count
  in the reward (invalid penalty, weight 1.0)

## Rules

- Same field names and units for every run. If a field must change, tell
  evaluation before the run, not after.
- One run = one summary JSON + one trajectory JSON, saved in the repo or
  shared with the run ID in the file name.
- Save failed and partial runs too, marked in the summary. Do not delete
  run data - the presentation needs training and evaluation run data.
