# Required data

Evaluation can only score what is saved. Each run must include the two
files below. This is the required data format for evaluation.

## File 1 - run metadata (JSON, one per run)

File name: `<run_id>_summary.json`

Fields:

- `run_id` - unique ID, same ID as in the evaluation manifest
- `policy_type` - baseline | rule_based | trained_agent
- `agent_version` and immutable policy checksum (trained agent only)
- `code_commit` - git commit hash
- `seed`
- `scenario_id` and occupancy-profile version from the approved scenario manifest
- environment and scoring versions
- `start_time`, `end_time` - simulated time range
- `time_step_minutes`
- terminal status and stop/failure reason; preserve partial outputs for
  failed, cancelled, or interrupted runs

## File 2 - time series (CSV, one row per time step per room)

File name: `<run_id>_timeseries.csv`

Columns:

| Column | Meaning |
|---|---|
| timestamp | Simulated date/time of the step |
| room | living_room or bedroom |
| indoor_temp_c | Indoor temperature |
| outdoor_temp_c | Outdoor temperature |
| occupancy | 0 = empty, 1 = occupied |
| anyone_home | 0 = whole house vacant, 1 = someone home |
| occupancy_profile | Approved profile ID/version used for this run |
| light_level | Light level in the room |
| hvac_mode | off / heat / cool / auto |
| hvac_running | 0 or 1 |
| target_temp_c | Current target temperature |
| light_on | 0 or 1 |
| action | Agent action taken at this step |
| energy_kwh | Energy used in this step |
| electricity_price | Price at this step |
| reward | Reward at this step (training runs) |

## Rules

- Same column names and units for every run. If a column must change,
  tell evaluation before the run, not after.
- One run = one summary JSON + one time-series CSV, saved in the repo or
  shared with the run ID in the file name.
- Save failed and partial runs too, marked in the summary. Do not delete
  run data - the presentation needs training and evaluation run data.
