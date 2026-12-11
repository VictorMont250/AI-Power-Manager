# SmartHome RL -- Agent Integration Contract

**Status:** Draft v1\
**Purpose:** Define the interface between the RL agent and the rest of
the SmartHome application.

> This is an integration draft. Field names, data types, units, and
> schema versions must be agreed upon by the team before implementation.

> **Decision status:** MVP §4 approves the RL-internal
> `action-space-v1` as `MultiDiscrete([2, 4, 25, 2, 4, 25])`, with
> 16–28 °C setpoints in 0.5 °C increments. This draft's public-command
> examples and proposed 1 °C increment are not approvals of the public
> command contract. HVAC target requiredness, off-mode serialization,
> changed-only/no-op semantics, and duplicate/conflicting-command handling
> still require Backend and Simulator/environment confirmation.

## 1. Agent responsibility

The RL agent recommends actions for the lighting and HVAC systems in two
rooms: `living` and `bedroom`.

Its objective is to maintain user comfort while reducing electricity
consumption and cost. **Comfort takes precedence over cost.**

The agent receives a representation of the current smart-home state and
returns recommended commands. It does not directly control physical
devices, update the frontend, or execute commands.

## 2. Input -- What the agent receives

The backend provides the current smart-home state. An observation
builder converts that state into the normalized vector expected by the
trained model.

### 2.1 Input fields

  ------------------------------------------------------------------------------------
  Scope             Field                          Meaning           Proposed
                                                                     representation
  ----------------- ------------------------------ ----------------- -----------------
  House             `current_price_per_kwh`        Current           Number,
                                                   electricity price currency/kWh

  House             `next_price_per_kwh`           Price in the next Number,
                                                   tariff period     currency/kWh

  House             `minutes_until_price_change`   Time until tariff Number, minutes
                                                   changes           

  House             `tariff_period`                Current tariff    One-hot:
                                                   period            off-peak,
                                                                     mid-peak, peak

  House             `time_of_day`                  Time within the   Sine and cosine
                                                   day               values

  House             `is_weekend`                   Whether it is a   0 or 1
                                                   weekend           

  House             `outdoor_temperature_c`        Current outdoor   Number, °C
                                                   temperature       

  House             `outdoor_light`                Daylight signal   Day/night
                                                                     indicator

  Each room         `indoor_temperature_c`         Current room      Number, °C
                                                   temperature       

  Each room         `occupied`                     Whether someone   0 or 1
                                                   is present        

  Each room         `asleep`                       Whether the       0 or 1
                                                   occupant is       
                                                   asleep            

  Each room         `light_on`                     Current light     0 or 1
                                                   state             

  Each room         `hvac_mode`                    Current HVAC mode One-hot: off,
                                                                     heat, cool, auto

  Each room         `setpoint_c`                   Current HVAC      Number, °C
                                                   target            

  Each room         `hvac_running`                 Whether HVAC is   0 or 1
                                                   operating         
  ------------------------------------------------------------------------------------

The room fields use the same structure for the living room and bedroom.

### 2.2 Observation representation

The model receives a **normalized numeric vector**, not an arbitrary
JSON object. The backend/agent integration layer is responsible for:

1.  Receiving the current home state.
2.  Validating and mapping fields to the agreed observation schema.
3.  Applying the same normalization statistics used during training.
4.  Passing the resulting vector to the model.

The observation schema must be versioned. The application must not
silently add, remove, or reorder fields.

### 2.3 Example source state

This is an illustrative application-level payload before conversion to
the model's numeric observation vector. It is not the final Gymnasium
observation format.

``` json
{
  "schema_version": "1.0",
  "house": {
    "current_price_per_kwh": 0.18,
    "next_price_per_kwh": 0.25,
    "minutes_until_price_change": 30,
    "tariff_period": "mid_peak",
    "time_of_day": "18:30",
    "is_weekend": false,
    "outdoor_temperature_c": 4.5,
    "outdoor_light": "night"
  },
  "rooms": {
    "living": {
      "indoor_temperature_c": 19.0,
      "occupied": true,
      "asleep": false,
      "light_on": false,
      "hvac_mode": "off",
      "setpoint_c": 21.0,
      "hvac_running": false
    },
    "bedroom": {
      "indoor_temperature_c": 18.0,
      "occupied": true,
      "asleep": true,
      "light_on": false,
      "hvac_mode": "heat",
      "setpoint_c": 19.0,
      "hvac_running": true
    }
  }
}
```

The example values are illustrative, not fixed tariff rates or comfort
requirements.

## 3. Output -- What the agent returns

The agent returns **recommended commands** in a structured JSON object
containing a `commands` array.

Each command identifies the operation (`type`), target room (`room`),
and requested setting.

### 3.1 Supported command formats

**Lighting command**

``` json
{
  "type": "set_light",
  "room": "bedroom",
  "on": true
}
```

  Field    Type      Allowed values / meaning
  -------- --------- ----------------------------
  `type`   String    `set_light`
  `room`   String    `living` or `bedroom`
  `on`     Boolean   `true` = on; `false` = off

**HVAC command**

``` json
{
  "type": "set_hvac",
  "room": "bedroom",
  "mode": "heat",
  "targetC": 21.0
}
```

  Field       Type     Allowed values / meaning
  ----------- -------- ------------------------------------
  `type`      String   Draft value: `set_hvac`
  `room`      String   Draft values: `living` or `bedroom`
  `mode`      String   Draft values: `off`, `heat`, `cool`, or `auto`
  `targetC`   Number   Proposed target in °C; requiredness by mode is OPEN

This draft proposes 16--28 °C in 1 °C increments. It is not the approved
internal action grid, which is 16--28 °C in 0.5 °C increments. Backend and
Simulator/environment must confirm public validation and simulator acceptance
before public integration.

For alignment with the decoder, the proposed public v1 behavior is that
`heat`, `cool`, and `auto` require `targetC`; `off` omits `targetC` rather than
sending `null`. The complete requested state plus changed-only commands and
empty-list no-op are also proposed. Duplicate/conflicting commands for the
same room/control should be rejected atomically rather than resolved by order.
These are proposals, not decisions established by this draft or current API
behavior; Backend and Simulator/environment must approve them. The MVP's
atomic rejection of invalid commands is a requirement.

### 3.2 Complete example response

``` json
{
  "schema_version": "1.0",
  "commands": [
    {
      "type": "set_light",
      "room": "bedroom",
      "on": true
    },
    {
      "type": "set_hvac",
      "room": "bedroom",
      "mode": "heat",
      "targetC": 21.0
    },
    {
      "type": "set_light",
      "room": "living",
      "on": false
    },
    {
      "type": "set_hvac",
      "room": "living",
      "mode": "off"
    }
  ]
}
```

This illustrates draft output formatting only. Omitting `targetC` for `off`
matches the current RL decoder and API acceptance, but remains a public
contract proposal pending owner approval. It does not guarantee that the agent
will choose these actions for the example input.

### 3.3 Output behavior and responsibilities

-   The agent produces recommendations; it does not confirm that a
    device has executed them.
-   The backend validates commands before applying them.
-   The Simulator/environment owns and enforces physical safety constraints;
    Backend validates public commands and routes accepted commands to it.
    Any actuator limits or HVAC minimum on/off times beyond the MVP-approved
    15 °C indoor minimum require Simulator/environment confirmation.
-   Invalid commands must be rejected and logged, not silently converted
    into different commands.
-   The raw model action and decoded commands should both be retained
    for debugging and experiment analysis.
-   The command schema must be versioned.

The internal model action (currently a `MultiDiscrete` action) is not
the public command format. A deterministic decoder converts it into the
typed commands above.

## 4. Application responsibilities

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  Frontend                            Display room conditions, controls,
                                      agent recommendations, energy use,
                                      costs, and results

  Backend API                         Receive requests and coordinate
                                      application components

  Observation builder                 Validate and transform application
                                      state into the model observation

  RL agent -- inference               Load the trained model, receive
                                      observations, and select actions

  Action decoder                      Convert the raw model action into
                                      typed JSON commands

  Backend/environment                 Validate and apply commands,
                                      enforce safety, and update the
                                      simulated home

  Smart-home environment              Simulate temperature, lighting,
                                      HVAC behavior, occupancy, and
                                      energy consumption

  Training pipeline                   Train/evaluate models and save
                                      configurations, metrics,
                                      checkpoints, and artifacts

  Reporting/visualization             Present experiment and simulation
                                      results
  -----------------------------------------------------------------------

## 5. Expected communication flow

``` text
Frontend
   |
   | Starts simulation / requests an agent decision
   v
Backend API
   |
   | Provides current smart-home state
   v
Observation Builder
   |
   | Validated, normalized observation vector
   v
Trained RL Agent (inference)
   |
   | Raw model action
   v
Action Decoder
   |
   | Typed JSON commands
   v
Backend Validation & Safety Layer
   |
   | Accepted commands are applied
   v
Smart-Home Environment
   |
   | Updated state, energy use, and evaluation metrics
   v
Backend API
   |
   v
Frontend Dashboard
```

## 6. Integration requirements

1.  The initial version supports two rooms: `living` and `bedroom`.
2.  Observation, action, and command schemas must be versioned.
3.  Inference must support deterministic predictions for consistent
    evaluation.
4.  The backend must be able to load and use a trained model without
    running the training pipeline.
5.  The frontend must not need to know about PPO, PyTorch, Gymnasium, or
    Stable-Baselines3.
6.  The backend validates commands and enforces safety before applying
    them.
7.  Comfort scores, bills, cumulative rewards, and other evaluation-only
    values must not be included in the policy observation.
8.  The model's normalization statistics and compatible observation
    manifest must be loaded with the model.
9.  The backend should be able to use a mock agent response while the
    trained agent is under development.

## 7. What each team member can develop independently

  -----------------------------------------------------------------------
  Area                                Suggested starting work
  ----------------------------------- -----------------------------------
  Backend                             Room state models, simulation API,
                                      command validation, safety layer,
                                      and energy calculations

  Frontend                            Two-room dashboard, temperature and
                                      lighting displays, simulation
                                      controls, and results views

  Data/visualization                  Energy consumption, electricity
                                      cost, comfort metrics, and
                                      historical charts

  RL agent                            Observation/action definitions,
                                      environment integration, reward
                                      function, PPO training, evaluation,
                                      and model release
  -----------------------------------------------------------------------

## 8. Items to finalize together

-   Exact comfort temperature bands.
-   Setpoint range and valid increments.
-   Tariff schedule, currency, and units.
-   Reward weights and reward normalization.
-   Held-out evaluation seeds.
-   Sleep/wake-up and occupancy schedule details.
-   Whether the agent receives information about upcoming occupancy.
-   Whether action masking is necessary.
-   Whether the public inference interface returns only commands or also
    optional diagnostic metadata.

## 9. Integration principle

**The agent decides; the backend validates and executes; the frontend
displays.**

This separation allows the frontend and backend to be developed using
mock observations and responses while the RL agent is being implemented
and trained. It also keeps the training implementation independent from
the rest of the application.
