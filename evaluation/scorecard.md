# Final project scorecard

Fill this in from the saved evaluation runs. Every number here must match a
run recorded in `evaluation_manifest.yaml`.

## Run information

- Date of final evaluation:
- Code commit:
- Seed: 42
- Environment version: smart-house-env-v1.1
- Scoring version: score-v1
- State schema: house-state-v1
- Decision schema: policy-decision-v1
- Scenarios used: canonical weeks (WK-WIN, WK-WIN-HOME, WK-TRV, WK-SUM,
  WK-SHO) and the full-year run (YR-ALL)
- Plans: standard, tou, tod
- Comfort band (proposed, MVP decision #5): occupied and awake 20-23 C,
  occupied and sleeping 17-20 C
- Policies compared: fixed baseline, rule-based (`rule-based-baseline-v1`),
  trained agent (PPO, frozen release)
- Trained policy version:
- Trained policy checksum:

## Main results (per scenario)

| Metric | Fixed baseline | Rule-based | Trained agent | Notes |
|---|---|---|---|---|
| Total energy (kWh) | | | | |
| Total cost (CAD) | | | | |
| Average comfort violation (min/day) | | | | |
| Peak power (kW) | | | | |
| Total reward | | | | |
| Mean comfort score (0-100) | | | | From the API comfort score |
| HVAC starts | | | | Short cycling check |
| Energy savings vs fixed baseline (%) | - | | | 100 x (baseline - policy) / baseline |

## Full-year results

From the annual evaluation (`/api/v1/evaluation/year` shape), per policy:

- Monthly: lighting / heating / cooling kWh, energy cost, $20.08 fixed
  charge, bill total, comfort score, HVAC starts
- Annual summary: total kWh, total cost, average comfort score, HVAC starts

| Policy | Total energy (kWh) | Bill total (CAD) | Avg comfort score | HVAC starts |
|---|---|---|---|---|
| Fixed baseline | | | | |
| Rule-based | | | | |
| Trained agent | | | | |

## Behaviour checks

| Check | Fixed baseline | Rule-based | Trained agent |
|---|---|---|---|
| No heating + cooling at the same time | | | |
| No short cycling | | | |
| Lights follow occupancy | | | |
| Recovers comfort after occupancy change | | | |
| Commands valid, setpoints within 16-28 C | | | |
| Invalid commands rejected and recorded | | | |

## Decision summary

- Best policy on energy:
- Best policy on comfort:
- Trade-off decision (comfort vs energy) and who agreed it:
- Known limits of this evaluation:

## Freeze checklist

- [ ] All runs saved and listed in the evaluation manifest
- [ ] Scorecard numbers match the saved run files
- [ ] A saved trajectory replays its run (MVP acceptance criteria)
- [ ] Presentation slides use these exact numbers
- [ ] Replay of the final run works from the saved data
