# Required data

Evaluation can only score what is saved. The formats below follow the MVP
requirements (`MVP_REQUIREMENTS.md` on main, sections 3, 4 and 6) and the
data API on main (Seungjae, PR #6). If a run does not produce these files,
it is not valid.

## Source data (provided by the data API, `Backend/API/`)

`dataset.csv` - one row per room per hour, 17,520 rows, weather year
2025-12-07 to 2026-12-06 (Halifax, Open-Meteo). Columns, exactly:

`outdoor_c, hour, month, weekday, price_cents, is_peak, zone_loss_kw_per_c, setpoint_c, light_kw, zone, kwh`

- `zone` is `living` or `bedroom`
- Plans: `standard` (19.128 cents/kWh), `tou`, `tod`; bills add the
  $20.08/month fixed charge

Endpoints evaluation uses:

- `GET /api/v1/timeline` - hourly timeline for a date
- `GET /api/v1/observation` - current house state for the agent
- `GET /api/v1/trajectory` - trajectory of the rule-based baseline for a date
- `GET /api/v1/evaluation/year` - monthly reports and annual summary

## House state (what the policy sees, MVP section 3)

One shared, versioned state format everywhere: `house-state-v1`.

```json
{
  "schemaVersion": "house-state-v1",
  "simulation": {
    "step": 42,
    "timestamp": "2026-01-15T07:00:00-04:00",
    "timeZone": "America/Halifax",
    "timeStepMinutes": 60,
    "outdoorTempC": -4.5
  },
  "electricity": { "pricePerKwh": 0.19, "currency": "CAD" },
  "household": { "anyoneHome": true },
  "rooms": {
    "living": {
      "occupied": false, "indoorTempC": 18.7, "lightOn": false,
      "hvac": { "mode": "heat", "target": 20, "running": true }
    },
    "bedroom": {
      "occupied": true, "indoorTempC": 18.2, "lightOn": false,
      "hvac": { "mode": "heat", "target": 19, "running": true }
    }
  }
}
```

Rules from the MVP requirements:

- The state is the current simulator state - never rebuilt by the
  frontend or by evaluation.
- No evaluation-only values in the state given to the policy: no comfort
  scores, no final bills, no cumulative rewards, no future information.
- The `electricity` block is included only if cost-aware control is
  approved; otherwise the price stays simulator-side.
- Unsupported schema versions and missing required values are rejected
  with an explicit error, never a partial state.

## Policy decisions (what the policy returns, MVP section 4)

Decisions use the `policy-decision-v1` shape. `requestedState` is the
complete desired control state; `commands` contains only the changes.

```json
{
  "schemaVersion": "policy-decision-v1",
  "policyVersion": "ppo-demo-001",
  "observationSchemaVersion": "house-state-v1",
  "deterministic": true,
  "requestedState": {
    "living": { "lightOn": false, "hvacMode": "heat", "targetC": 19 },
    "bedroom": { "lightOn": true, "hvacMode": "off" }
  },
  "commands": [
    { "type": "set_hvac", "room": "bedroom", "mode": "heat", "targetC": 20 }
  ]
}
```

- Command types: `set_light` {type, room, on} and
  `set_hvac` {type, room, mode, targetC}; an empty `commands` list means
  no device changes are needed
- `room` is `living` or `bedroom`; `mode` is off / heat / cool / auto;
  active modes require `targetC` from 16-28 C in 0.5 C increments; `off`
  omits it from both the command and `requestedState`
- The raw PPO action is saved with the decision, for debugging
- Invalid commands are rejected and recorded - never silently fixed -
  and count in the reward (invalid penalty, weight 1.0)

## File 1 - run metadata (JSON, one per run)

File name: `<run_id>_summary.json`

Fields (MVP section 6):

- `run_id` - unique ID, same ID as in the evaluation manifest
- `policy_type` - fixed | rule_based | trained_agent
- `policy_name` - e.g. `rule-based-baseline-v1` for the API policy
- `policy_version` - immutable release version of the frozen policy
- `policy_checksum` - checksum of the policy release artifact
- `code_commit` - git commit hash
- `seed`
- `scenario_id` - ID from `canonical_scenarios.md`
- `occupancy_profile` - routine | home | travel
- `occupancy_profile_version`
- `plan` - standard | tou | tod
- `environment_version` - `smart-house-env-v1.1`
- `scoring_version` - `score-v1`
- `state_schema` - `house-state-v1`
- `decision_schema` - `policy-decision-v1`
- `status` - complete | failed | interrupted
- `start_time`, `end_time` - run start and end, and the simulated range
- `time_step_minutes` - 60

## File 2 - trajectory (JSON, one per run)

File name: `<run_id>_trajectory.json`

A chronological record with enough information to **replay the run**
(MVP section 6). One record per step, each containing:

- `step` and `timestamp`
- The house state for the step (`house-state-v1`), or a reference to it
- Occupancy for the step
- The raw policy action and the decoded decision (`policy-decision-v1`:
  `requestedState` + `commands`)
- The validation result for the commands (accepted / rejected, with reason)
- The resulting room and device state after the simulator step
- Metric data for the step: energy (lighting / heating / cooling kWh),
  cost added, comfort per room

Run totals recorded with the trajectory: `hvac_starts`, total energy,
total cost.

For the rule-based baseline, the API's `trajectory-v1` output may be
saved as-is; the step records above are what evaluation needs from the
trained agent's runs so all policies are scored the same way.

## Rules

- Same field names and units for every run. If a field must change, tell
  evaluation before the run, not after.
- One run = one summary JSON + one trajectory JSON, saved in the repo or
  shared with the run ID in the file name.
- Save failed and interrupted runs too, with their partial trajectories,
  diagnostics, and any completed metrics, marked in the summary. Do not
  delete run data - the presentation needs training and evaluation run
  data.
- Training reward is recorded with training runs only. Evaluation files
  report evaluation metrics - the two are never mixed (MVP sections 5-6).
