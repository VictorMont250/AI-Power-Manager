# RL Observation Manifest: `observation-v1`

- **Status:** Initial project specification
- **Observation schema version:** `observation-v1`
- **Source state schema:** `house-state-v1`
- **Owner:** RL Agent / Training
**Output:** Flat `float32` vector with shape `[23]`

This manifest defines the numerical observation passed to the PPO policy. It
maps the current authoritative simulator state; it does not define simulator
dynamics, public commands, or the shared house-state contract.

## 1. Decisions captured

The following decisions were provided for this initial version:

- Include the current electricity price and all three per-room HVAC fields:
  requested mode, target temperature, and actual running state.
- Use the MVP's proposed `house-state-v1` JSON shape and canonical rooms
  `living` then `bedroom`.
- Use `off`, `heat`, `cool`, and `auto` as the current HVAC mode values.
- Include hour-of-day as sine and cosine features. Exclude raw timestamp,
  simulation step, and time-step configuration from the policy vector.
- Exclude day-of-week unless weekday-dependent behavior is added to the MVP.
- Exclude upcoming occupancy.
- Standardize continuous features using statistics calculated on training
  data. Persist and reuse those statistics for evaluation and inference.
- Reject missing/unsupported price data; do not impute it.
- A change to features, order, encoding, data types, or normalization semantics
  requires a new observation schema version. Each model records its exact
  observation schema version.

The temperature and price limits in section 4 are temporary development
validation limits. They are not comfort bands, safety limits, or assertions
about physical system limits.

## 2. Source state and mapping rules

The mapper consumes the current simulator state using the selected MVP
`house-state-v1` proposed JSON shape. `schemaVersion` must equal
`house-state-v1`. The relevant fields are:

- `schemaVersion`
- `simulation.step`, `simulation.timestamp`, `simulation.timeZone`,
  `simulation.timeStepMinutes`, and `simulation.outdoorTempC`
- `electricity.pricePerKwh` and `electricity.currency`
- `household.anyoneHome`
- `rooms.living` and `rooms.bedroom`, each with `occupied`, `indoorTempC`,
  `lightOn`, and `hvac.mode`, `hvac.targetC`, and `hvac.running`

The selected source shape includes `simulation.step` as metadata, but it is not
a policy feature. The MVP minimum requires simulation time as a timestamp or a
step, plus time resolution. This manifest requires `timestamp` because hour of
day is an observation feature; it also requires `timeStepMinutes` in the source
state to satisfy the MVP's time-resolution requirement. Do not pass either
`step` or `timeStepMinutes` to the policy.

| Source field | Requirement and meaning | Type / allowed values |
|---|---|---|
| `schemaVersion` | Required; identifies the source contract | String; must equal `house-state-v1` |
| `simulation.timestamp` | Required; identifies the current simulation instant | ISO 8601 timestamp string with explicit UTC offset, as specified by the MVP |
| `simulation.timeZone` | Required to derive local hour; identifies the house's simulation calendar | Time-zone identifier; exact type/format and allowed identifiers are not specified by the MVP and must follow the shared contract |
| `simulation.step` | Source metadata from the selected proposed JSON shape; not a policy feature | Example is an integer; exact type, range, and optionality are not fixed by the MVP |
| `simulation.timeStepMinutes` | Required source metadata for simulation time resolution; not a policy feature | Example is a number; exact type, allowed value, and range are not fixed by the MVP |

The MVP marks exact field types, units, and optionality as open. For source
fields whose type or allowed values are not specified above, follow the
approved shared `house-state-v1` contract; do not infer constraints from sample
values. In particular, this manifest does not choose a simulation cadence or
set a range for `step` or `timeStepMinutes`.

The timestamp must identify an instant with an explicit UTC offset, and
`simulation.timeZone` supplies the house's simulation calendar. Derive local
hour from the instant converted to that time zone. Let `h` be the local hour
including fractional minutes and seconds:

```text
hour_sin = sin(2 * pi * h / 24)
hour_cos = cos(2 * pi * h / 24)
```

The raw timestamp, time zone, simulation step, and `timeStepMinutes` are not
features. Time zone and timestamp are still needed to derive hour-of-day. Keep
the other simulator metadata in the source state even though it is not sent to
the policy.

Reject a missing or unsupported `schemaVersion`, missing required source
fields, non-finite numeric values, unrecognized HVAC modes, invalid currencies,
and values outside the configured validation limits. For `timeZone`, reject
identifiers that cannot be resolved by the configured time-zone database. Do
not silently coerce, clip, or impute invalid or missing data.

## 3. Canonical feature order

Continuous values are standardized as specified in section 5. Boolean and
one-hot values remain identity encoded. For room features, repeat the listed
sequence first for `living`, then for `bedroom`.

| Index | Feature name | Source field / derivation | Input type and unit | Encoding |
|---:|---|---|---|---|
| 0 | `hour_sin` | `simulation.timestamp` converted to `simulation.timeZone` | Derived number; unitless | Sine formula above; standardize |
| 1 | `hour_cos` | `simulation.timestamp` converted to `simulation.timeZone` | Derived number; unitless | Cosine formula above; standardize |
| 2 | `anyone_home` | `household.anyoneHome` | Boolean; unitless | `false → 0`, `true → 1` |
| 3 | `outdoor_temp_c` | `simulation.outdoorTempC` | Number; °C | Standardize |
| 4 | `electricity_price_cad_per_kwh` | `electricity.pricePerKwh`, with `electricity.currency == "CAD"` | Number; CAD/kWh | Standardize |
| 5 | `living_occupied` | `rooms.living.occupied` | Boolean; unitless | `false → 0`, `true → 1` |
| 6 | `living_indoor_temp_c` | `rooms.living.indoorTempC` | Number; °C | Standardize |
| 7 | `living_light_on` | `rooms.living.lightOn` | Boolean; unitless | `false → 0`, `true → 1` |
| 8 | `living_hvac_mode_off` | `rooms.living.hvac.mode` | Enum; unitless | One-hot; mode order below |
| 9 | `living_hvac_mode_heat` | `rooms.living.hvac.mode` | Enum; unitless | One-hot |
| 10 | `living_hvac_mode_cool` | `rooms.living.hvac.mode` | Enum; unitless | One-hot |
| 11 | `living_hvac_mode_auto` | `rooms.living.hvac.mode` | Enum; unitless | One-hot |
| 12 | `living_hvac_target_c` | `rooms.living.hvac.targetC` | Number; °C | Standardize |
| 13 | `living_hvac_running` | `rooms.living.hvac.running` | Boolean; unitless | `false → 0`, `true → 1` |
| 14 | `bedroom_occupied` | `rooms.bedroom.occupied` | Boolean; unitless | `false → 0`, `true → 1` |
| 15 | `bedroom_indoor_temp_c` | `rooms.bedroom.indoorTempC` | Number; °C | Standardize |
| 16 | `bedroom_light_on` | `rooms.bedroom.lightOn` | Boolean; unitless | `false → 0`, `true → 1` |
| 17 | `bedroom_hvac_mode_off` | `rooms.bedroom.hvac.mode` | Enum; unitless | One-hot; mode order below |
| 18 | `bedroom_hvac_mode_heat` | `rooms.bedroom.hvac.mode` | Enum; unitless | One-hot |
| 19 | `bedroom_hvac_mode_cool` | `rooms.bedroom.hvac.mode` | Enum; unitless | One-hot |
| 20 | `bedroom_hvac_mode_auto` | `rooms.bedroom.hvac.mode` | Enum; unitless | One-hot |
| 21 | `bedroom_hvac_target_c` | `rooms.bedroom.hvac.targetC` | Number; °C | Standardize |
| 22 | `bedroom_hvac_running` | `rooms.bedroom.hvac.running` | Boolean; unitless | `false → 0`, `true → 1` |

For each HVAC mode, exactly one corresponding one-hot element is `1`; the
other three are `0`. The accepted source values are `off`, `heat`, `cool`, and
`auto`.

## 4. Input validation limits

These are configurable, temporary engineering limits for development-time input
validation. They do not define comfort or safety behavior. Validate raw source
values before normalization.

| Input field | Minimum | Maximum | Additional constraint |
|---|---:|---:|---|
| `rooms.{room}.indoorTempC` | -10 °C | 50 °C | Finite number |
| `simulation.outdoorTempC` | -50 °C | 50 °C | Finite number |
| `electricity.pricePerKwh` | 0 CAD/kWh | 2 CAD/kWh | Finite number; currency must be `CAD` |
| `rooms.{room}.hvac.targetC` | 15 °C | 30 °C | Finite number on a 0.5 °C increment grid |

The setpoint limits and increment are temporary development assumptions and
must remain configurable. The configured range is inclusive. Reject a target
outside the configured range or off its increment grid; do not clamp it.

For boolean inputs, accept boolean values and encode them as `0` or `1`.
Reject other types rather than interpreting arbitrary truthy/falsy values.
Validate the HVAC mode against the four values above.

## 5. Normalization

For each continuous feature index, calculate its mean and population standard
deviation (`ddof=0`) from the training split only:

```text
normalized = (value - training_mean) / training_std
```

If a feature has zero training standard deviation, use a divisor of `1`; its
normalized value is then `0` for the constant training value. Apply the saved
per-index statistics unchanged during validation, held-out testing, and
inference.

Continuous indices are `0`, `1`, `3`, `4`, `6`, `12`, `15`, and `21`.
Boolean and one-hot indices are identity encoded and are not standardized.
Standardized continuous outputs are not restricted to the raw input limits.

Persist, alongside every trained model:

- Observation schema version `observation-v1`.
- The ordered feature names (or an exact reference to this manifest).
- Per-index training means and standard deviations.
- The validation-limit configuration used for the run.

Reject incompatible observation schema versions at model load/inference time.
Do not calculate or update normalization statistics during evaluation or
inference.

## 6. Exclusions

The following do not appear in this version's policy vector:

- Raw timestamp, simulation step, and `timeStepMinutes`.
- Day-of-week.
- Upcoming occupancy schedules.
- `asleep` and `occupantCount`.
- Evaluation-only comfort scores, final bills, and cumulative rewards.
- Fields from older or separate observation drafts that are not in the
  approved source-state feature set.

## 7. Versioning

This manifest defines `observation-v1` with a 23-element output. Any change to
the feature set, canonical order, encoding, input data types, or normalization
semantics requires a new observation schema version and corresponding tests.
Every model artifact must identify the exact observation schema version and
carry the normalization statistics used to train it.

Changing temporary validation-limit configuration does not by itself change the
feature vector; record the exact limits with each run. If a change alters
normalization semantics or the meaning of a feature, create a new schema
version.
