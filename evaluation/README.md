# Evaluation

This folder holds the testing and evaluation work for the AI Power Manager
smart house project. The goal is to check the agent fairly: same conditions,
same scenarios, and energy and comfort reported together.

Updated Dec 9, 2026 to match the RL agent integration contract draft v1
(Victor, PR #8) and the data API on main (Seungjae, PR #6 and #7).

## Settings used in these files

These values come from the code on main (`Backend/API/api.py`) and the
integration contract draft v1 (`Backend/RL_Agent/`):

- Rooms: `living`, `bedroom`
- Comfort band, occupied and awake: 20-23 C
- Comfort band, occupied and sleeping: 17-20 C
- Setpoint range: 16-28 C, in 1 C steps
- Plans: `standard`, `tou`, `tod` (Nova Scotia Power rates, in the data API)
- Environment version: `smart-house-env-v1.1`
- Scoring version: `score-v1`
- Observation schema: `obs-v1` (21 values, fixed order, in the contract)
- Fixed seed for evaluation runs: 42
- Time step: 1 hour
- Energy savings formula: 100 x (baseline energy - policy energy) / baseline energy

Note on the comfort band: the first version of these files used 20-22 C
occupied, from the scope plan. The contract draft lists that difference as
an open issue. These files now use the values in the code and the contract
(20-23 C awake, 17-20 C sleeping). If the team decides a different band,
change it here and in the manifest, then re-run - do not mix bands inside
one comparison.

## What we compare

From the contract draft (section 6), every evaluation compares, under
identical conditions:

1. Fixed baseline - same settings all the time
2. Rule-based - the data API's built-in policy `rule-based-baseline-v1`
3. Trained agent - PPO, from `Backend/RL_Agent/src/train/`

Identical conditions means: same weather, same occupancy scenario, same
plan, same starting conditions, same seed. Comparisons are made over a
full week, plus one full-year run (contract section 6, and the API's
`/api/v1/evaluation/year` report).

## Metrics

The contract draft (section 6) fixes these five:

| Metric | Unit | Better |
|---|---|---|
| Total energy | kWh | Lower |
| Total cost | CAD | Lower |
| Average comfort violation | minutes per day outside the comfort band | Lower |
| Peak power | kW | Lower |
| Total reward | total | Higher |

Reported beside them, from the same runs:

| Metric | Unit | Better |
|---|---|---|
| Mean comfort score | 0-100 | Higher |
| HVAC starts | starts in the run | Lower (avoid short cycling) |
| Energy savings vs fixed baseline | % | Higher |

No energy saving is claimed unless comfort is reported beside it.

## Rules

- Use the canonical scenarios in `canonical_scenarios.md`. Do not invent
  new scenarios for final numbers.
- Do not tune the agent on the evaluation scenarios.
- Save every run: training and evaluation run data is needed for the
  presentation.
- Record every run in `evaluation_manifest.yaml` format (one entry per run).
- Final numbers go in `scorecard.md`, and the presentation must be able to
  reproduce them from the saved runs.

## Open issues evaluation is tracking

From the contract draft (section 7). These are not decided by evaluation;
they are recorded in the manifest for every run until the team decides:

- The observation from the API includes the price, but the architecture
  document says the agent must not see the price. The manifest records
  `price_visible_to_agent` for each run.
- The reward weights (comfort 1.0, light 0.5, cost 0.3, cycling 0.1,
  invalid 1.0) are preliminary.
- Action masking is not decided.

## Workflow

1. Team confirms the comfort band and metric set (one decision, written here).
2. Run data is provided in the format in `required_data.md` (the data API
   formats, plus the same trajectory format for the trained agent).
3. Evaluation runs the canonical scenarios for fixed baseline, rule-based,
   and trained agent.
4. Results are recorded in the manifest and filled into `scorecard.md`.
5. Scorecard is frozen before the final slides are finished.

## Files

- `canonical_scenarios.md` - the fixed scenario list
- `evaluation_manifest.yaml` - template for recording runs
- `scorecard.md` - the final project scorecard
- `required_data.md` - required data format for each run
