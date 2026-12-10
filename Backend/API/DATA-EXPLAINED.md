# AI House — The Data, Explained in Plain English

This document explains **what the data is, where it comes from, and what
every field means**, so anyone on the team can use it without guessing.

## 1. The house we are simulating

A small house in Halifax with **two rooms**:

- **Living room** — bigger, loses heat faster, lights used in the evening
- **Bedroom** — smaller, heated mainly at night/morning

Each room has a **heat pump** for heating and a **light**. That's it — two
rooms, two devices per room, exactly as in the team scope document.

## 2. Where each piece of data comes from

| Piece | Source | Real or simulated? |
|---|---|---|
| Outdoor temperature | Open-Meteo API, Halifax (44.6488, −63.5752) | **Real measured data** (archive + forecast) |
| Electricity price | Nova Scotia Power official residential tariffs (from May 1, 2026) | **Real prices** |
| Energy use (kWh) per room | Physics model (heat loss + heat-pump efficiency) | Simulated from the real temperatures |
| Occupancy | Three fixed scenarios from the team spec (Appendix D) | Simulated schedules |

Prices: standard plan **19.128 ¢/kWh** flat; TOU plan charges **37.321 ¢/kWh**
at winter peak; TOD plan drops to **12.436 ¢/kWh** overnight. Every plan also
has a fixed **$20.08/month** base charge, which appears in the yearly
evaluation.

## 3. Occupancy scenarios (why energy changes when nobody is home)

These describe legacy API behavior, not the approved training profiles in
`MVP_REQUIREMENTS.md` section 3.

- `routine` — weekdays: everyone out 09:00–17:00. Empty rooms get a
  **−2 °C setback** (heated less); lights only turn on in occupied rooms.
- `home` — someone is home all day, normal heating everywhere.
- `travel` — the house is empty for the whole day. Heating is held at the
  **15 °C prototype setpoint**, matching the approved minimum numerically.
  This does not guarantee actual indoor temperature stays at or above 15 °C
  and must not be treated as safety enforcement.

## 4. The dataset (`dataset.csv`) — column by column

17,520 rows = 8,760 hours (one full year) × 2 rooms. One row = one room for
one hour.

| Column | Meaning | Example |
|---|---|---|
| `outdoor_c` | Outdoor temperature that hour (°C, real Halifax data) | 0.6 |
| `hour` | Hour of day, 0–23 | 0 |
| `month` | Month, 1–12 | 12 |
| `weekday` | Day of week (0 = Monday … 6 = Sunday) | 6 |
| `price_cents` | Electricity price that hour (¢/kWh, depends on the plan) | 19.128 |
| `is_peak` | 1 if it's a peak-price hour, else 0 | 0 |
| `zone_loss_kw_per_c` | How fast the room leaks heat (living 0.095, bedroom 0.055) | 0.095 |
| `setpoint_c` | The temperature the room is trying to hold that hour (after occupancy setback) | 17.0 |
| `light_kw` | Light power that hour (0 if the room is empty or it's daytime) | 0.0 |
| `zone` | `living` or `bedroom` | living |
| **`kwh`** | **Target: energy the room used that hour (kWh)** | 0.5612 |

## 5. The timeline JSON — field by field

`GET /api/v1/timeline` returns one day as 24 hourly entries:

- `outdoor_c` — real temperature that hour
- `price_cents_kwh`, `period` — price and whether it was `peak` / `off-peak`
- `occupancy` — who was home (`anyone_home`, and per room)
- `zones.living` / `zones.bedroom` — `kwh` total, split into `heat_kwh`
  (heat pump) and `light_kwh` (lighting)
- `total_kwh`, `cost_cents` — the whole house that hour

## 6. The machine-learning model

- **Job:** predict one room's energy use for one hour (`kwh`).
- **Inputs:** the 9 feature columns above (plus the room itself).
- **Model:** RandomForest, 200 trees. Trained on 14,016 rows, tested on
  3,504 rows (80/20 split, seed 42).
- **Scores:** **R² 0.9998 · MAE 0.0009 kWh · RMSE 0.0049 kWh.**

**An honest note about that score:** the training target was produced by our
own physics model, which is a fixed formula of the same features — so the
forest is learning a known formula, and a near-perfect score is expected.
The value of this part is the complete pipeline (prepare → train → evaluate
→ save → load and serve over the API). Later, the same code can be retrained
on real meter data (e.g. a utility Green Button export) without changing
anything else. We also validated the simulation against a real Halifax
household's NS Power bills: the model overestimates winter heating for a
detached house vs. an apartment, which is a good discussion point for the
final report — the model needs calibration per housing type.

## 7. What each teammate can build on this

- **ML part:** train your own model on `dataset.csv` (see
  `TEAM-QUICKSTART.md` §3) and compare it with `/api/v1/predict`.
- **Agent part:** use `/api/v1/observation` (one step, `obs-v1` schema) and
  send actions to `POST /api/v1/commands` (`set_light`, `set_hvac` — invalid
  commands are rejected with an explanation, and every decision is logged at
  `/api/v1/decisions`).
- **Frontend / playback part:** `/api/v1/trajectory` gives 24 hourly frames
  with indoor-temperature dynamics for one day — made for playback.
- **Report part:** `/api/v1/evaluation/year` gives monthly kWh, cost, and a
  0–100 comfort score for a full year, per plan and scenario — good material
  for comparing strategies (e.g. how much `travel` mode saves vs. `routine`).
