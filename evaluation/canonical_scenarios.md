# Canonical evaluation scenarios

This is a working scenario list, not an approved final protocol. Before
reporting comparisons, the evaluation team must version the scenario
definitions and match weather, occupancy schedules, starting conditions, and
seeds across policies. Seed 42 is an example, not the complete held-out seed
set.

The scope document proposes 20-23 C as an initial comfort-band placeholder;
the occupied, sleeping, unoccupied, and whole-house-away limits remain open
for team approval. The proposed 16-28 C HVAC setpoint range must not be used
as an away comfort band.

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

## Required occupancy coverage from scope v1.1

Appendix D requires training and evaluation to cover the following
reproducible profiles. Exact schedules, profile IDs, and whether future
arrival/departure information is visible to the policy remain open decisions.
The current list above does not yet fully specify these profiles.

- Normal daily routine with different room-use times.
- Sleeping: bedroom occupied overnight and living room vacant.
- Room-to-room movement with a timestamped occupancy transition.
- Workday absence and return.
- Weekend/home day.
- Extended whole-house absence, including a sustained month-long travel case.
- Unexpected departure and arrival without long advance notice.

Policy comparisons must use the same approved profile version and schedule.
The replay trajectory must preserve room occupancy and household presence at
each simulation step.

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
