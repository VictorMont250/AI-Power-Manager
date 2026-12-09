# Canonical evaluation scenarios

These are the fixed scenarios for evaluation. Every policy (fixed baseline,
rule-based, trained agent) runs the **same** scenarios with the **same**
weather, plan, and seed (42), so the numbers are comparable.

The scenarios below only use what the data API on main can actually run
(`Backend/API/`): the API scenarios `routine`, `home`, `travel`, the plans
`standard`, `tou`, `tod`, and the weather year in `dataset.csv`
(2025-12-07 to 2026-12-06, Halifax).

Comfort bands (contract draft v1): occupied and awake 20-23 C, occupied
and sleeping 17-20 C. Time step: 1 hour.

API scenario meanings (from the data API):

- `routine` - wake 06:30, away 08:00-17:00, home 17:00-22:30, sleep 22:30-06:30
- `home` - someone home all day and all night
- `travel` - away for the whole week

## Canonical weeks (full-week comparisons, contract section 6)

| ID | Week (Mon-Sun) | Season | API scenario | Plans | Main thing it checks |
|---|---|---|---|---|---|
| WK-WIN | 2026-01-05 to 2026-01-11 | Winter | routine | standard, tou, tod | Heating cost vs comfort in cold weather |
| WK-WIN-HOME | 2026-01-05 to 2026-01-11 | Winter | home | tou | Heating with people home all day |
| WK-TRV | 2026-01-05 to 2026-01-11 | Winter | travel | standard | Away behaviour, no wasted heating |
| WK-SUM | 2026-07-06 to 2026-07-12 | Summer | routine | standard, tou | Cooling cost vs comfort in hot weather |
| WK-SHO | 2026-10-05 to 2026-10-11 | Shoulder | routine | tod | Sensible mode choice (no heat/cool fights) |

## Full-year run

| ID | Period | API scenarios | Plans | Reported as |
|---|---|---|---|---|
| YR-ALL | 2025-12-07 to 2026-12-06 | routine, home, travel | standard, tou, tod | Per month and annual summary, same shape as the API report `/api/v1/evaluation/year` (lighting / heating / cooling kWh, energy cost, $20.08 fixed charge, bill total, comfort score, HVAC starts) |

## Behaviour checks (pass/fail, every scenario)

Checked from the trajectory frames (see `required_data.md`):

- No heating and cooling in the same hour in the same room
  (`heatingKwh` and `coolingKwh` never both above 0 for one step)
- No rapid on/off short cycling of HVAC (`hvac_starts` stays reasonable)
- Lights on only when the room is occupied (`lightOn` vs occupancy)
- Temperature returns to the comfort band in reasonable time after an
  occupancy change
- Agent commands only in the contract format (`set_light`, `set_hvac`),
  setpoints inside 16-28 C
- Agent never changes time, weather, bills, or scores directly

## Notes

- The weeks are fixed inside the dataset weather year, so every policy
  sees exactly the same weather.
- Seasonal split: winter weeks, one summer week, one shoulder week, plus
  the full-year run reported per month.
