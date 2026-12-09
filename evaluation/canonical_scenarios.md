# Canonical evaluation scenarios

These are the fixed scenarios for evaluation. Every policy (fixed baseline,
rule-based, trained agent) runs the **same** scenarios with the **same**
weather, occupancy profile, and seed (42), so the numbers are comparable
(matched conditions, MVP requirements section 6).

The scenarios below only use what the data API on main can actually run
(`Backend/API/`): the occupancy profiles `routine`, `home`, `travel`, the
plans `standard`, `tou`, `tod`, and the weather year in `dataset.csv`
(2025-12-07 to 2026-12-06, Halifax).

Comfort bands (proposed, MVP decision #5): occupied and awake 20-23 C,
occupied and sleeping 17-20 C. Time step: 1 hour.

Occupancy profiles (from the data API):

- `routine` - wake 06:30, away 08:00-17:00, home 17:00-22:30, sleep 22:30-06:30
- `home` - someone home all day and all night
- `travel` - away for the whole week

## Canonical weeks (full-week comparisons)

| ID | Week (Mon-Sun) | Season | Occupancy profile | Plans | Main thing it checks |
|---|---|---|---|---|---|
| WK-WIN | 2026-01-05 to 2026-01-11 | Winter | routine | standard, tou, tod | Heating cost vs comfort in cold weather |
| WK-WIN-HOME | 2026-01-05 to 2026-01-11 | Winter | home | tou | Heating with people home all day |
| WK-TRV | 2026-01-05 to 2026-01-11 | Winter | travel | standard | Away behaviour, no wasted heating |
| WK-SUM | 2026-07-06 to 2026-07-12 | Summer | routine | standard, tou | Cooling cost vs comfort in hot weather |
| WK-SHO | 2026-10-05 to 2026-10-11 | Shoulder | routine | tod | Sensible mode choice (no heat/cool fights) |

## Full-year run

| ID | Period | Occupancy profiles | Plans | Reported as |
|---|---|---|---|---|
| YR-ALL | 2025-12-07 to 2026-12-06 | routine, home, travel | standard, tou, tod | Per month and annual summary, same shape as the API report `/api/v1/evaluation/year` (lighting / heating / cooling kWh, energy cost, $20.08 fixed charge, bill total, comfort score, HVAC starts) |

## Behaviour checks (pass/fail, every scenario)

Checked from the saved trajectory and decision records (see
`required_data.md`):

- No heating and cooling in the same hour in the same room
- No rapid on/off short cycling of HVAC (HVAC starts stay reasonable)
- Lights on only when the room is occupied
- Temperature returns to the comfort band in reasonable time after an
  occupancy change
- Commands only in the `policy-decision-v1` format, setpoints inside
  16-28 C; invalid commands are rejected and recorded, never silently fixed
- The policy never sets temperature, time, occupancy, energy, bills, or
  comfort scores directly (MVP requirements, section 4)

## Notes

- The weeks are fixed inside the dataset weather year, so every policy
  sees exactly the same weather.
- Seasonal split: winter weeks, one summer week, one shoulder week, plus
  the full-year run reported per month.
- The evaluation horizon and the held-out seed set are decision #7 in the
  MVP requirements (section 10) - open until the team agrees. Until then,
  the canonical weeks above and seed 42 are the working set.
