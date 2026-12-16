# Final project scorecard

Filled from the saved evaluation runs below. Every number here matches a
run recorded in MLflow (run IDs listed under Run information).

## Run information

- Date of final evaluation: 2026-12-13
- Code commit: 39eba09 (merge of PR #27, upstream main)
- Seed: 42
- Environment version: smart-house-env-v1.1
- Scoring version: scorecard-v1
- State schema: house-state-v1
- Decision schema: policy-decision-v1
- Scenario used: working_weekday, 100 steps x 15 minutes (25 hours)
- Comfort band: occupied and awake 20-23 C, occupied and sleeping 17-20 C
- Policies compared: rule-based (`rule-based-baseline-v1`) and trained
  agent (`ppo-training-001`, frozen model
  `Backend/RL_Agent/reports/ppo_training.zip`)
- MLflow run IDs: baseline `b0d8573c561c45d38e885849bf905b0e`,
  PPO `e2bc9f7647cd4ef9b0ab622f350f53f3`
- Test verification on same commit: 226/229 Python tests passed
  (3 failures in RL_Agent: stale `rl_agent.eval`/`rl_agent.release` import test,
  EpisodeMetricsCallback `model` attribute); frontend `npm run build`
  passed.

## Main results (working_weekday, seed 42, 100 steps)

| Metric | Rule-based | Trained agent (PPO) | Notes |
|---|---|---|---|
| Total energy (kWh) | 4.76 | 1.66 | PPO uses 65% less energy |
| Total cost (CAD) | 0.95 | 0.33 | |
| Discomfort total (C-hours) | 44.03 | 16.25 | PPO 63% lower |
| Discomfort below band (C-hours) | 44.03 | 5.86 | |
| Discomfort above band (C-hours) | 0.00 | 10.39 | |
| Lighting waste (room-hours) | 13 | 9 | |
| HVAC starts | 56 | 29 | Short cycling check |
| Invalid actions | 0 | 0 | |
| Total reward | -31.60 | -14.17 | Higher is better |
| Energy savings vs rule-based (%) | - | 65 | 100 x (baseline - policy) / baseline |

## Behaviour checks

| Check | Rule-based | Trained agent |
|---|---|---|
| Commands valid, setpoints within 16-28 C | Yes | Yes |
| Invalid actions recorded | 0 | 0 |
| HVAC auto-mode steps | 0 | 1 |

## Decision summary

- Best policy on energy: Trained agent (PPO)
- Best policy on comfort: Trained agent (PPO)
- Trade-off decision: No trade-off in this run; PPO is better on
  energy, cost, comfort, lighting waste, and HVAC starts.
- Known limits of this evaluation: single seed (42), single scenario
  (working_weekday), 100 steps instead of a full week; canonical
  scenarios S1-S6 are defined but not yet wired to the simulator, so
  `scenario` is a logging label; HVAC mode "auto" is recorded as a
  placeholder in the scorecard; identity normalization statistics are
  used for both policies. Full-year and fixed-baseline runs were not
  part of this evaluation.
