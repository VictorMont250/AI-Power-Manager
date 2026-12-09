# Canonical evaluation scenarios

These are the fixed scenarios for evaluation. Every policy (baseline,
rule-based, trained agent) runs the **same** scenarios with the **same**
weather, occupancy, starting conditions, and seed (42), so the numbers are
comparable.

Default comfort bands (scope plan v1.1, to be confirmed by the team):
occupied 20-22 C, away 16-28 C.

| ID | Scenario | Conditions | Main thing it checks |
|---|---|---|---|
| W1 | Winter weekday, occupied | Cold outdoor temperature, people home daytime and evening | Heating cost vs comfort |
| W2 | Winter night, sleeping | Cold, occupants asleep at night | Night setback without comfort loss |
| W3 | Winter day, away | Cold, house empty in daytime | Away band use, no wasted heating |
| S1 | Summer weekday, occupied | Hot outdoor temperature, people home | Cooling cost vs comfort |
| S2 | Summer night, sleeping | Warm night, occupants asleep | Night cooling behaviour |
| S3 | Summer day, away | Hot, house empty in daytime | No wasted cooling while away |
| M1 | Shoulder season, mixed | Mild weather, normal occupancy | Sensible mode choice (no heat/cool fights) |
| P1 | High price period | Electricity price high for part of the day | Load shifting / lower use at peak price |
| P2 | Low price period | Electricity price low for part of the day | Pre-heating / pre-cooling when energy is cheap |
| O1 | Person enters a room | Occupancy changes from empty to occupied | Agent reacts to occupancy change |
| O2 | Person leaves a room | Occupancy changes from occupied to empty | Agent stops wasting energy in empty room |

## Behaviour checks (pass/fail, every scenario)

- No heating and cooling at the same time in the same room
- No rapid on/off short cycling of HVAC
- Lights on when a room is occupied and dark; off when not needed
- Temperature returns to the comfort band in reasonable time after an
  occupancy change
- Agent never changes time, weather, bills, or scores directly

## Notes

- Seasonal split: winter scenarios (W1-W3), summer scenarios (S1-S3), plus
  mixed and price/occupancy scenarios.
- A full final evaluation should also include one full-year run when the
  system is ready, reported per month (bill and comfort score).
