# Final project scorecard

Fill this in from the saved evaluation runs. Every number here must match a
run recorded in `evaluation_manifest.yaml`.

## Run information

- Date of final evaluation:
- Code commit:
- Seed: 42
- Scenarios used: canonical scenarios (W1-W3, S1-S3, M1, P1, P2, O1, O2)
- Approved occupied/sleeping/unoccupied/away comfort and safety limits: TBD
- Policies compared: baseline (no agent), rule-based controller, trained agent

## Main results

| Metric | Baseline (no agent) | Rule-based | Trained agent | Notes |
|---|---|---|---|---|
| Total energy (kWh) | | | | |
| Energy savings vs baseline (%) | - | | | 100 x (baseline - policy) / baseline |
| Peak demand (kW) | | | | |
| Occupied comfort (% time in band) | | | | |
| Temperature deviation (degree-hours) | | | | |
| HVAC starts per day | | | | |
| Cumulative reward | | | | |

## Behaviour checks

| Check | Baseline | Rule-based | Trained agent |
|---|---|---|---|
| No heating + cooling at the same time | | | |
| No short cycling | | | |
| Lights follow occupancy and darkness | | | |
| Recovers comfort after occupancy change | | | |

## Decision summary

- Best policy on energy:
- Best policy on comfort:
- Trade-off decision (comfort vs energy) and who agreed it:
- Known limits of this evaluation:

## Freeze checklist

- [ ] Occupancy profile definitions and comfort/safety limits are approved and versioned
- [ ] All runs saved and listed in the evaluation manifest
- [ ] Scorecard numbers match the saved run files
- [ ] Presentation slides use these exact numbers
- [ ] Replay of the final run works from the saved data
