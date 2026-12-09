# Evaluation

This folder holds the testing and evaluation work for the AI Power Manager
smart house project. The goal is to check the agent fairly: same conditions,
same scenarios, and energy and comfort reported together.

## Scope status and evaluation assumptions

The Smart House Team Scope & Delivery Plan v1.1 is a proposed agreement, not
evidence that its open decisions have been approved. These evaluation files
are working templates; do not treat their current values as signed-off
protocol settings.

- The scope gives 20-23 C as an initial comfort-band placeholder. The final
  occupied band, sleeping treatment, unoccupied band, and whole-house-away
  safety envelope still require approval.
- The proposed 16-28 C range is an HVAC action/setpoint bound, not an away
  comfort band.
- Seed 42 is a reproducibility example, not the complete held-out comparison
  protocol. The evaluation team must define the approved seed set.
- Energy savings formula: 100 x (baseline energy - agent energy) / baseline
  energy.

## What we compare

Every evaluation run compares, under identical conditions:

1. Baseline (no agent)
2. Rule-based controller
3. Trained agent

Identical conditions means: same weather, same occupancy schedule, same
starting temperatures, same comfort targets, same seed.

## Metrics

| Metric | Unit | Better |
|---|---|---|
| Total energy | kWh | Lower |
| Energy savings vs baseline | % | Higher |
| Peak demand | kW | Lower |
| Occupied comfort | % of occupied time inside the comfort band | Higher |
| Temperature deviation | degree-hours outside the comfort band | Lower |
| HVAC switching | starts per day | Lower (avoid short cycling) |
| Cumulative reward | total | Higher |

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

## Workflow

1. Team confirms the comfort band and metric set (one decision, written here).
2. Run data is provided in the format in `required_data.md`.
3. Evaluation runs the canonical scenarios for baseline, rule-based, and
   trained agent.
4. Results are recorded in the manifest and filled into `scorecard.md`.
5. Scorecard is frozen before the final slides are finished.

## Files

- `canonical_scenarios.md` - the fixed scenario list
- `evaluation_manifest.yaml` - template for recording runs
- `scorecard.md` - the final project scorecard
- `required_data.md` - required data format for each run
