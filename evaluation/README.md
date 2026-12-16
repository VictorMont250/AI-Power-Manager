# Evaluation

This folder holds the testing and evaluation work for the AI Power Manager
smart house project. The goal is to check the agent fairly: same conditions,
same scenarios, and energy and comfort reported together.

Updated Dec 9, 2026 to follow the MVP requirements
(`MVP_REQUIREMENTS.md` on main, Priscilla, PR #9), which build on the RL
agent integration contract draft v1 (Victor, PR #8) and the data API
(Seungjae, PR #6 and #7).

## Evaluation responsibilities (MVP requirements, sections 2 and 6)

- Run a **frozen policy** in one evaluation environment per run.
- Use **matched conditions** for policy comparisons: same environment
  version, weather, occupancy schedule, initial conditions, and seed.
- Save **manifests, metrics, and trajectories** for every run - including
  partial results when a run fails or is interrupted.
- Keep **training reward separate** from reported evaluation metrics
  (energy, cost, comfort, HVAC starts).

## Settings used in these files

Values from the code on main (`Backend/API/api.py`) and the contract
draft. Per the MVP requirements (section 10), these are **proposed until
the team approves them** - they must be agreed before baseline training
and final evaluation:

- Rooms: `living`, `bedroom`
- State schema: `house-state-v1` (MVP requirements, section 3)
- Decision schema: `policy-decision-v1` (MVP requirements, section 4)
- Comfort band, occupied and awake: 20-23 C
- Comfort band, occupied and sleeping: 17-20 C
- Setpoint range: 16-28 C, in 1 C steps
- Plans: `standard`, `tou`, `tod` (Nova Scotia Power rates, in the data API)
- Environment version: `smart-house-env-v1.1`
- Scoring version: `score-v1`
- Fixed seed for evaluation runs: 42
- Time step: 1 hour
- Energy savings formula: 100 x (baseline energy - policy energy) / baseline energy

Note on the comfort band: the first version of these files used 20-22 C
occupied, from the scope plan. These files use the values in the code
(20-23 C awake, 17-20 C sleeping). Comfort limits are decision #5 in the
MVP requirements (section 10) - if the team decides a different band,
change it here and in the manifest, then re-run. Do not mix bands inside
one comparison.

## What we compare

Every evaluation compares, under identical conditions:

1. Fixed baseline - same settings all the time
2. Rule-based - the data API's built-in policy `rule-based-baseline-v1`
3. Trained agent - PPO, from `Backend/RL_Agent/rl_agent/train/`, evaluated as a
   frozen, versioned policy release (MVP requirements, section 5)

Comparisons are made over a full week, plus one full-year run (the API's
`/api/v1/evaluation/year` report has the same monthly shape).

## Metrics

From the contract draft (section 6), reported for every run:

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
  reproduce them from the saved runs. A saved trajectory must be enough
  to replay its run (MVP acceptance criteria, section 9).

## Open issues evaluation is tracking

From the MVP requirements (sections 3 and 10). These are not decided by
evaluation; they are recorded in the manifest for every run until the
team decides:

- **Price visibility:** the state sent to the policy includes the
  electricity price only if cost-aware control is approved (MVP section
  3). The architecture document says the agent must not see the price.
  The manifest records `price_visible_to_agent` for each run.
- **Comfort limits** (decision #5) and **evaluation horizon, scoring
  version, held-out seeds** (decision #7) are open until the team agrees.
- Approved initial reward weights are discomfort 1.0, energy cost 0.3,
  lighting 0.5, and equipment switching 0.1. The legacy invalid-action weight
  of 1.0 is not part of the MVP reward formula.
- Reward normalization scales (discomfort 2 °C·h, energy cost 1 CAD,
  lighting 1 room-hour, equipment switching 2 starts) are approved; component
  definitions remain open. Normalized components are not clipped in the
  initial reward version.

## Workflow

1. Team approves the open decisions in MVP section 10 (schemas, comfort
   limits, evaluation horizon and seeds).
2. Run data is provided in the format in `required_data.md`.
3. Evaluation runs the canonical scenarios for fixed baseline, rule-based,
   and the frozen trained policy.
4. Results are recorded in the manifest and filled into `scorecard.md`.
5. Scorecard is frozen before the final slides are finished.

## Files

- `canonical_scenarios.md` - the fixed scenario list
- `evaluation_manifest.yaml` - template for recording runs
- `scorecard.md` - the final project scorecard
- `required_data.md` - required data format for each run
- `scorecard.py` - computes scorecard-v1 metrics from a recorded trajectory
- `test_scorecard.py` - hand-computed tests for the scorecard computation

## Scorecard computation

`scorecard.py` computes the `scorecard-v1` metrics from a recorded
trajectory, so every policy (fixed baseline, rule-based, trained agent) is
scored by the same code:

- Energy use (kWh) and energy cost (CAD)
- Discomfort below / above the comfort band (degC*h, per room, using the
  occupancy state at each step: occupied 20-23 C, sleeping 17-20 C,
  unoccupied/away minimum 15 C with no maximum)
- Lighting waste (room-hours with a light on in an unoccupied room)
- HVAC switching starts (off -> heat/cool/fan transitions per room)
- Invalid / rejected actions (counted, not a reward term)
- Total reward: negative weighted sum of the normalized terms
  (weights discomfort 1.0, energy 0.3, lighting 0.5, switching 0.1;
  normalization discomfort 2 degC*h, energy 1 CAD, lighting 1 room-hour,
  switching 2 starts; no clipping)

Input is one record per simulator step in the format documented in
`scorecard.py` (see also `required_data.md`). The module is pure standard
library with no simulator dependency, and it raises on malformed records
instead of silently scoring them.

Run the tests (expected values are hand-computed from the approved reward):

    python evaluation/test_scorecard.py
    # or: python -m pytest evaluation/test_scorecard.py
