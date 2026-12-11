# Smart House RL Agent MVP Requirements

**Status:** Authoritative MVP requirements; items marked **OPEN** still require team approval
**Purpose:** Define a small, end-to-end version of the smart-house RL system
that connects training, evaluation, backend data access, and a live demo.

This document describes a target for an under-construction project. It does
not claim that the agent is trained, the frontend is complete, or that
proposed values below have been approved. Decisions marked **OPEN** require
team agreement before they are used for baseline training or final evaluation.

## 1. MVP outcome

Deliver a reproducible system that can:

1. Train a PPO policy to control lighting and HVAC in a simulated two-room
   house.
2. Save every training attempt and package a selected policy for inference.
3. Evaluate that frozen policy under reproducible conditions and save its
   metrics and trajectory.
4. Let the backend retrieve training/evaluation records and artifacts.
5. Run a live, seeded demo in which a valid house state is passed to the
   trained policy, its commands are applied to the simulator, and the resulting
   state is shown.

The MVP must use the same authoritative simulator for training, evaluation,
and live demo. The policy selects device commands; the simulator owns physical
state transitions and outcomes.

## 2. System loop and ownership

```text
House state
    -> versioned observation builder
    -> frozen or training policy (invoked by the simulation/training loop)
    -> action decoder
    -> command validation
    -> authoritative simulator step
    -> next house state, reward, and recorded events
```

For evaluation and live demo, the backend/session runner owns this loop. The
frontend starts or controls a session and receives its updates; it does not
send a new inference request for every simulation step.

| Team/component | MVP responsibility |
|---|---|
| Training | Implement the PPO policy and training setup; produce versioned releases; archive successful and unsuccessful training attempts. |
| Evaluation | Run a frozen policy in one evaluation environment per run; use matched conditions for policy comparisons; save manifests, metrics, and trajectories, including partial results on failure. |
| Backend | Validate and version shared contracts; ingest/index run manifests; provide run and artifact retrieval; own demo/evaluation sessions and invoke the policy adapter and simulator internally. |
| Frontend | Start, pause, resume, or stop a demo session; receive/present session updates and browse run data. Do not call the policy once per simulator step. |
| Simulator/environment | Own and maintain the authoritative simulator implementation, occupancy schedules, state transitions, thermostat behavior, safety constraints, energy use, reward, and recorded next state. It must not be reimplemented by Training, Backend, or Frontend. |

The approved minimum indoor-temperature safety limit is **15 °C** for occupied,
sleeping, unoccupied, and whole-house-away scenarios. This is a simulator safety
constraint, not a comfort target or a training reward component. If normal
simulation dynamics would take a room below 15 °C, the simulator applies
emergency heating to keep the room at or above 15 °C. Emergency heating energy
and its variable electricity cost are included in the interval measurements and
reward, and the intervention is recorded in simulator diagnostics.

The simulator distinguishes thermal output from electrical input. The thermal
energy required to raise a room from its normally simulated temperature to
15 °C is calculated from the room's thermal capacitance. Emergency-heating
runtime is derived from that thermal energy and the HVAC's thermal output
(`heating_power`). Electrical consumption is derived from that runtime and the
HVAC electrical input power (`hvac_power_watts`), then multiplied by the
applicable tariff to obtain variable electricity cost.

### Authoritative simulator boundary

The Simulator/environment team owns and maintains the authoritative simulator
and its versioned interface. Backend owns public command validation and
session orchestration. Training adapts the interface to Gymnasium; it must not
reimplement simulator transitions.

The required interface shape is:

```text
reset(*, seed: int | None = None, options: Mapping[str, object] | None = None)
    -> tuple[HouseStateV1, Mapping[str, object]]

step(validated_commands: list[public command objects])
    -> tuple[HouseStateV1, float, bool, bool, Mapping[str, object]]
```

The `step` result fields, in order, are the complete next state,
simulator-determined scalar reward, `terminated`, `truncated`, and diagnostic
info. `terminated` is reserved for an explicitly defined simulator terminal
condition. Reaching the configured episode horizon returns `truncated=True`;
ordinary time-limit completion does not set `terminated=True`. The `info`
mapping includes reward measurements, `reward-v1` as the reward version, and
relevant diagnostics, including emergency-heating interventions.

`max_episode_steps` is an approved optional reset option. The simulator keeps
a configured default horizon and accepts `reset(options={"max_episode_steps":
N})` to override it for an episode. The supplied value must be a positive
integer. Reaching the configured horizon returns `truncated=True`.

Backend validates commands before calling `step`. If any command is invalid,
reject the complete action atomically, apply none, leave simulator state/time
unchanged, record structured validation errors, and produce no transition
reward. Reset/step failures must be surfaced explicitly; implementations must
not silently coerce invalid input or return success-shaped fallback data.
Failed transitions must not partially modify state or advance simulation time.
At the simulator library boundary, reset/step failures must raise an explicit
error (or use an explicitly agreed typed RPC error); they must not be converted
to a normal transition result. Concrete error types remain for
Simulator/environment confirmation.

This defines the required boundary, not a claim that the authoritative
implementation already exists. Simulator/environment and Backend must still
confirm the maintained implementation/package, concrete public command and
info schemas, scenario behavior, simulation cadence, explicitly defined
terminal conditions, and concrete failure types. `max_episode_steps` is
approved; other reset options remain unapproved.

## 3. Shared state and observation contract

The teams must agree on one versioned contract and use it in training,
evaluation, backend inference, and demo. The following is the proposed MVP
minimum; exact names, types, units, and optionality are **OPEN** until approved.

### Required information

- Simulation timestamp or step and time resolution.
- Outdoor temperature.
- Current electricity price and units if cost-aware control is approved.
- Whether anyone is home.
- For each controlled room:
  - Indoor temperature.
  - Occupied/vacant state.
  - Current light state.
  - Requested HVAC mode, target temperature, and actual HVAC-running state.

Use the same canonical room identifiers everywhere. `living` and `bedroom` are
the proposed identifiers, pending approval.

### Proposed JSON shape

The following example defines the proposed shared house-state boundary. It is
the application/simulator state, not necessarily the numeric tensor passed
directly into PPO. If electricity price is not approved as an observation,
remove `electricity` from the agent-facing observation while retaining it as
simulator state as needed.

```json
{
  "schemaVersion": "house-state-v1",
  "simulation": {
    "step": 42,
    "timestamp": "2026-01-15T07:00:00-04:00",
    "timeZone": "America/Halifax",
    "timeStepMinutes": 60,
    "outdoorTempC": -4.5
  },
  "electricity": {
    "pricePerKwh": 0.19,
    "currency": "CAD"
  },
  "household": {
    "anyoneHome": true
  },
  "rooms": {
    "living": {
      "occupied": false,
      "indoorTempC": 18.7,
      "lightOn": false,
      "hvac": {
        "mode": "heat",
        "targetC": 20,
        "running": true
      }
    },
    "bedroom": {
      "occupied": true,
      "indoorTempC": 18.2,
      "lightOn": false,
      "hvac": {
        "mode": "heat",
        "targetC": 19,
        "running": true
      }
    }
  }
}
```

In this proposal, `timestamp` is an ISO 8601 timestamp with an explicit UTC
offset, and `timeZone` identifies the house's simulation calendar. The sample
time step, temperature values, price, currency, and room identifiers are
examples; confirm them with the teams. Do not send future occupancy schedules
to the policy unless that information is approved and consistently available
during training and evaluation. `occupantCount` and `asleep` are not required
as policy-observation fields by default. To calculate lighting need under
section 5, the simulator must have or derive current room occupancy and
awake/asleep status. The approved source is the simulator's versioned
occupancy profiles extended with occupant activity, including awake/asleep
status. The following initial wake/sleep times are approved and use the
simulation's configured local time zone:

| Occupancy profile | Wake-up | Sleep begins |
|---|---:|---:|
| Working weekday | 07:00 | 23:00 |
| Weekend | 09:00 | 00:00 |
| Stay-at-home | 07:00 | 22:00 |

Occupants are awake from wake-up until sleep begins; sleeping continues until
the next wake-up. These times define activity only, not room occupancy or which
profile applies on a given date. Whether awake/asleep status is exposed to the
policy remains **OPEN**.

The following room-occupancy schedules are also approved. Times use the
simulation's configured local time zone; intervals include their start and
exclude their end. `Away` means neither modeled room is occupied.

| Time | Working weekday | Weekend | Stay-at-home |
|---|---|---|---|
| 00:00–07:00 | Bedroom | Bedroom | Bedroom |
| 07:00–08:00 | Living room | Bedroom | Living room |
| 08:00–09:00 | Away | Bedroom | Living room |
| 09:00–12:00 | Away | Living room | Living room |
| 12:00–14:00 | Away | Away | Bedroom |
| 14:00–15:00 | Away | Away | Living room |
| 15:00–17:00 | Away | Living room | Living room |
| 17:00–22:00 | Living room | Living room | Living room |
| 22:00–24:00 | Bedroom | Living room | Bedroom |

### Observation rules

- The observation represents the current simulator state, not an independently
  reconstructed or frontend-generated state.
- Do not expose evaluation-only comfort scores, final bills, cumulative
  rewards, or future information that is not consistently available during
  training and evaluation.
- Any normalization or preprocessing used during training must be packaged
  with the policy and applied identically during inference.
- Reject unsupported schema versions and invalid/missing required values
  explicitly.

## 4. Policy actions and command handling

The policy may control only room lighting and HVAC. It must not directly set
indoor/outdoor temperature, time, occupancy, energy consumption, bills, or
comfort scores.

**Approved RL-internal encoding: `action-space-v1`.** Use Gymnasium
`MultiDiscrete([2, 4, 25, 2, 4, 25])`, in this fixed order:
`[living_light, living_hvac_mode, living_setpoint, bedroom_light,
bedroom_hvac_mode, bedroom_setpoint]`.

| Component | Approved integer mapping |
|---|---|
| Lighting | `0 = off`, `1 = on` |
| HVAC mode | `0 = off`, `1 = heat`, `2 = cool`, `3 = auto` |
| Setpoint index `i` | `16.0 + 0.5 * i` °C for `i = 0..24` (16–28 °C inclusive) |

This is the PPO-internal representation, not the public command schema.
When the internal HVAC mode is `off`, ignore the setpoint component and decode
the requested target as `None`. Stable-Baselines3 PPO 2.9.2 was smoke-tested
with this exact space. Public room identifiers, command fields, target
requiredness, and command-update behavior still require the confirmations
below.

The policy-facing PPO action uses the approved RL-internal `action-space-v1`
encoding above. It is not the backend-facing decision. The latter uses the
proposed `policy-decision-v1` shape below.
`requestedState` is the complete desired control state; `commands` contains
only changes from the current state. Therefore, an empty command list means no
device changes are needed. This complete-state/changed-only convention remains
a public-contract proposal until Backend and Simulator/environment approve it.

```json
{
  "schemaVersion": "policy-decision-v1",
  "policyVersion": "ppo-demo-001",
  "observationSchemaVersion": "house-state-v1",
  "deterministic": true,
  "requestedState": {
    "living": {
      "lightOn": false,
      "hvacMode": "heat",
      "targetC": 19
    },
    "bedroom": {
      "lightOn": true,
      "hvacMode": "heat",
      "targetC": 20
    }
  },
  "commands": [
    {
      "type": "set_hvac",
      "room": "bedroom",
      "mode": "heat",
      "targetC": 20
    }
  ]
}
```

The raw PPO action should also be saved with the decision for debugging, but
its encoding is policy-specific and is not part of this public contract. The
backend applies validated commands through the simulator and can return a
`demo-step-v1` result containing the decision and the next
`house-state-v1` state. The policy response itself does not claim that a
command was applied.

### Public HVAC target and command-update decisions

The proposed public v1 mapping aligned with `action-space-v1` is:

| HVAC mode | Proposed public `targetC` behavior |
|---|---|
| `heat`, `cool`, `auto` | Required; value is selected from 16–28 °C in 0.5 °C increments |
| `off` | Omitted from the command and `requestedState`; do not serialize JSON `null` |

This is a proposal, not a confirmed Backend/Simulator agreement. It follows
the current decoder's active-mode target and off-mode omission. The API
prototype allows target omission for all modes, accepts 16–28 °C without
enforcing an increment, and rejects JSON `null`; the integration draft shows a
numeric target for every mode and proposes 1 °C increments. Backend and
Simulator/environment must explicitly confirm target requiredness,
serialization, and validation before public integration. If they retain the
API's optional-active-target behavior, the public adapter must document how it
represents the internal selected target without silently dropping it.

The public complete-`requestedState` plus changed-only-`commands` convention
and empty-list no-op are proposals from this MVP, not yet approved cross-team
semantics. The decoder emits at most one command for each room/control. The
API prototype currently overwrites earlier repeated commands for the same
control; that is observed prototype behavior, not an approved conflict rule.
Proposed public v1 handling is to reject duplicate commands for the same
room/control as a conflict, reject the complete action atomically, and never
use order-dependent last-command-wins behavior. Backend and
Simulator/environment must approve this policy and define idempotency before
it becomes binding.

### Proposed batched inference contract

The inference adapter accepts a batch of independent current states and
returns one separately correlated decision per state. It must not combine
commands from different states into one command list.

```typescript
type InferenceBatchRequestV1 = {
  schemaVersion: "inference-batch-v1";
  policyVersion: string;
  deterministic: boolean;
  requests: Array<{
    requestId: string;
    observation: HouseStateV1;
  }>;
};

type InferenceBatchResponseV1 = {
  schemaVersion: "inference-batch-v1";
  policyVersion: string;
  results: Array<
    | {
        requestId: string;
        status: "ok";
        decision: PolicyDecisionV1;
      }
    | {
        requestId: string;
        status: "error";
        error: {
          code: string;
          message: string;
        };
      }
  >;
};
```

`HouseStateV1` and `PolicyDecisionV1` refer to the shapes in Sections 3 and 4.
Each `requestId` must be unique within the batch; consumers correlate by ID,
not by array position. An invalid item should return an error for that item
without discarding successful decisions for other items. A batch-level failure
(for example, unsupported policy version) must fail explicitly.

Each successful result contains its own complete requested state and its own
commands, applied only to the simulator instance that supplied that
observation. The backend may batch states from parallel training
environments or concurrent evaluation/demo sessions into one policy call. A
single live house normally contributes one state per simulation step. Do not
batch future steps from the same house as if they were independent: each next
state depends on applying the previous decision and advancing that simulator.

The batch inference response can remain compact and return decisions keyed by
`requestId`. The backend must retain the exact observation sent for each ID and
join it to that ID's inference result and simulator transition. The operator
view and retrievable decision record must show each state beside its own
response; an aggregate batch result without per-state correspondence is not
sufficient.

Requirements:

- Backend validates public room IDs, command types, HVAC modes, and target
  bounds. If any command in an action is invalid, reject the entire
  action atomically before stepping the simulator: apply none of its commands,
  leave simulator state and time unchanged, and record structured validation
  errors. Do not silently coerce invalid input. No simulator transition or
  transition reward is produced; any separate invalid-action reward penalty
  remains **OPEN**.
- Batched inference returns one independently correlated result per input
  state; commands are never mixed across simulator instances.
- The simulator applies validated commands and determines actual HVAC
  operation, energy use, temperature changes, and reward.
- Every decision record links the input observation, raw policy action,
  decoded commands, validation result, and resulting state.
- The complete-desired-state plus changed-commands convention above is
  proposed for v1. Backend and Simulator/environment must approve it and
  document idempotency and duplicate/conflicting-command handling.

## 5. Training release and run archive

The training team must preserve a record for every attempt, including failed,
interrupted, cancelled, and underperforming attempts. A retry creates a new run
record rather than overwriting an earlier run.

During initial development training, an invalid PPO action or action that
cannot be decoded and validated must fail the current training attempt
explicitly. Do not clamp, coerce, substitute a no-op, or continue training.
Record the raw action and validation error with the failed attempt. Reject it
before the simulator step, so no simulator transition or transition reward is
produced. This fail-fast rule is diagnostic behavior; it does not define a
separate invalid-action reward penalty.

### Approved `reward-v1` training reward

The simulator owns scalar reward calculation and returns the scalar reward from
the authoritative five-result step contract. The RL Agent must not calculate a
competing scalar reward. It may consume simulator reward measurements for
diagnostics and reporting.

The approved `reward-v1` structure is:

```text
reward_t = -(
    discomfort_weight * normalized_discomfort_penalty_t
    + energy_cost_weight * normalized_energy_cost_t
    + lighting_weight * normalized_lighting_penalty_t
    + equipment_switching_weight * normalized_equipment_switching_penalty_t
)
```

The expanded initial `reward-v1` calculation is:

```text
reward_t = -(
    1.0 * discomfort_penalty_t / 2.0
    + 0.3 * energy_cost_t / 1.0
    + 0.5 * lighting_penalty_t / 1.0
    + 0.1 * equipment_switching_penalty_t / 2.0
)
```

- `discomfort_penalty_t`: discomfort at time step `t`, measured in °C·h.
  Occupied, awake rooms use the 20–23 °C comfort band. Occupied, sleeping rooms
  use the 17–20 °C comfort band. Unoccupied rooms have zero discomfort.
  The approved scale is **2 °C·h**.
- `energy_cost_t`: actual variable electricity cost for the completed interval,
  in CAD. Fixed charges are excluded. The approved scale is **1 CAD**.
- `lighting_penalty_t`: the room-time mismatch between actual lighting and
  lighting need, measured in room-hours. A room needs lighting when it is
  occupied and awake. Both unnecessary lighting and missing lighting are
  penalized. The approved scale is **1 room-hour**.
- `equipment_switching_penalty_t`: the number of HVAC false-to-true running
  transitions during the completed interval, measured in starts. A mode change
  while the unit is already running is not a new start. The approved scale is
  **2 starts**.
- Each normalized component is its raw component divided by the corresponding
  approved scale above, producing dimensionless values. Do not clip normalized
  component values in `reward-v1`.
- The corresponding weights control each component's contribution to the
  reward. The approved weights are: discomfort **1.0**, energy cost **0.3**,
  lighting **0.5**, and equipment switching **0.1**. A legacy invalid-action
  weight of 1.0 is not part of `reward-v1`.

The simulator calculates this scalar after each successful, completed
simulation interval. Invalid commands are rejected before the transition and
receive no reward penalty.

When implementing the function, use descriptive variable names corresponding
to these full component names; do not use abbreviated formula symbols as code
variable names. Keep the component values separately inspectable in training
diagnostics. The reward version is **reward-v1**. Changes to formulas, weights,
scales, or component semantics require a new reward version.

Every known HVAC unit must appear in interval measurements. An empty transitions
tuple means that the known unit had no running-start transitions during the
interval. Empty HVAC unit collections are invalid; missing measurements must
not be interpreted as zero.

### Minimum training run record

- Unique run ID, type, status, timestamps, code revision, and stop/failure
  reason.
- Training configuration, PPO settings, reward version, observation/action
  schema versions, environment version, random seeds, and dependency/runtime
  versions.
- Progress and diagnostics produced by the run, such as environment steps,
  episode returns, losses, and wall time.
- References and checksums for logs, metrics, checkpoints, and other artifacts
  that were produced.

### Minimum policy release

- Immutable policy version and artifact checksum.
- Policy weights and required preprocessing/normalization state.
- Compatible observation and action schema versions.
- PPO and reward configuration, code revision, dependency versions, and
  inference requirements.
- A deterministic inference entry point for evaluation and demo.

Training metrics and evaluation metrics must be clearly distinguished.

## 6. Evaluation records and protocol

- Each evaluation run uses one environment and one frozen policy.
- Record policy version/checksum, environment and scoring versions, seed,
  occupancy profile/version, configuration, status, and start/end times.
- Policy comparisons use matched environment versions, weather, occupancy
  schedules, initial conditions, and seeds.
- Save a chronological trajectory containing enough information to replay the
  run: observations or state references, occupancy, policy actions, decoded
  commands, resulting device/room state, timestamps, and relevant metric data.
- Save available partial trajectories, diagnostics, and completed metrics for
  failed or interrupted runs.
- Keep training reward separate from reported evaluation metrics, such as
  energy, cost, comfort, and HVAC starts.
- Evaluation horizon, metric definitions, scoring version, comfort limits,
  safety limits other than the approved 15 °C minimum, and held-out seed set
  are **OPEN** until approved.

For rapid development, short reproducible runs may be used for the first
vertical slice. If the team approves a full-year evaluation, the artifact
contract must support long trajectories and retrieval by chunks.

## 7. Backend data access and demo API

The backend must provide a stable, versioned way to:

- Ingest/register training and evaluation manifests idempotently.
- List/filter runs by type, status, policy version, and date.
- Retrieve run details and metrics.
- Retrieve policy release metadata and permitted artifacts.
- Retrieve trajectory data, supporting chunks for long runs.
- Create and control a live demo session using a selected policy, approved
  scenario, and seed.
- Batch independent current-state observations from parallel environments or
  concurrent sessions for one internal policy inference call.
- Deliver session updates containing the exact input state used, its matching
  policy output, command validation/application outcome, and resulting
  simulator state.
- Make the per-state decision trace retrievable and displayable, including
  failed inference or command validation; do not show only batch aggregates.

The backend/session runner loads the frozen policy once per session or worker
and invokes it internally when the simulation needs a decision. When multiple
independent environments or sessions need decisions, the runner may batch
their current observations into one policy call and route each result back by
`requestId`. A policy service may be separated from the backend later, but
any service-to-service inference calls remain backend-owned; they are not
frontend requests.

The frontend sends session-level commands (for example, create, pause, resume,
or stop), not one HTTP request per simulation step. Use a persistent update
channel such as server-sent events or WebSocket, or another agreed mechanism,
to deliver updates. The interface may render less frequently than the
simulator steps while the backend records every step needed for evaluation or
replay. Exact routes, update transport, and storage technology are
implementation choices. Training and evaluation artifacts must have durable
references and checksums; the browser must not need direct access to model or
storage credentials.

## 8. Live demo behavior

The demo creates **valid seeded states**, not arbitrary independent random
values. State generation should sample approved occupancy profiles and
plausible temperatures/device states within simulator constraints. A seed and
scenario/profile version must be shown so a demo can be repeated.

The frontend starts a session once. The backend then advances the simulation,
obtains a policy decision internally at the agreed simulation cadence,
optionally batches that state with independent states from other active
sessions, applies each result to its own simulator, records the transitions,
and publishes updates to the frontend. The UI must not trigger a separate
request for every policy decision. A manual single-step control may request
one simulator step for debugging.

For every update, keep the exact `house-state-v1` observation paired with its
`requestId`, policy response, validation outcome, and simulator result. Show
the state the policy actually received beside its requested state/commands.
Distinguish requested commands from commands accepted/applied by the simulator,
and show the resulting next state. For a batch, preserve and display each
state/result pair independently.

Show at minimum:

- Policy version, scenario, seed, and current house state.
- Room occupancy, temperature, light state, and HVAC state.
- Requested light/HVAC commands.
- Resulting state after the simulator step.
- Any validation error or unavailable artifact clearly.

The live demo loads a frozen policy. It must not silently train, update policy
weights, or invent missing state. The same policy and observation should
produce the same action when deterministic inference is selected.

## 9. MVP acceptance criteria

The MVP is accepted when:

1. A batch of versioned observations passes through the released policy and
   produces one schema-valid, correctly correlated command response per state.
2. Invalid or out-of-range commands cause the entire action to be rejected
   atomically and recorded; no commands are applied and simulator state/time
   do not advance.
3. The shared simulator applies valid commands and returns the next state;
   the policy cannot directly mutate physical state or evaluation outputs.
4. Training attempts, including failures, are discoverable with their
   available metadata and artifacts.
5. A selected policy can be evaluated under a recorded scenario and seed; the
   evaluation manifest and trajectory can be retrieved and replayed.
6. Backend run/artifact retrieval works for both training and evaluation
   records.
7. The live demo displays a seeded valid state, policy reaction, and resulting
   state, and can reproduce the decision. The backend advances multiple
   simulation steps within a session without requiring a frontend inference
   request for every step; batching independent sessions does not mix their
   commands or results. The exact state used and its corresponding inference
   and simulator response are visible and retrievable per decision.
8. Training reward, evaluation metrics, and simulator state are not conflated.

Numeric success thresholds for comfort, savings, and safety behavior must be
approved before they are used as pass/fail criteria; the system must not invent
those thresholds. The approved 15 °C minimum is a simulator safety constraint,
not by itself a performance target or an evaluation success threshold.

## 10. Decisions required before baseline training

1. Canonical public room IDs and public state/command schemas, units, and
   versions. The RL-internal `action-space-v1` is approved in section 4.
2. Simulation time step and the maintained authoritative implementation.
   The five-result reset/step contract is approved in section 2;
   Simulator/environment and Backend must confirm and deliver the maintained
   implementation, concrete command/info schemas, and cadence.
3. Public HVAC target bounds/increments and target requiredness by mode, plus
   command-update semantics, idempotency, and duplicate/conflicting-command
   handling. Internal encoding and its 16–28 °C / 0.5 °C grid are approved in
   section 4; public validation must be confirmed compatible with them.
4. Profile assignment/version ownership, observation visibility of planned
   arrivals/departures and awake/asleep status, and seeded profile variation.
   Extending simulator-owned profiles with occupant activity, the wake/sleep
   times, and the room-occupancy schedules in section 3 are approved.
5. Safety limits other than the approved 15 °C minimum indoor temperature
   across occupied, sleeping, unoccupied, and whole-house-away scenarios.
6. Evaluation horizon, metrics/scoring version, baseline, and held-out seeds.

## 11. Suggested delivery sequence

1. **Contract alignment:** use the approved internal `action-space-v1`;
   approve shared state/public-command schemas and confirm the authoritative
   simulator boundary; record remaining decisions as open.
2. **Training vertical slice:** implement the shared simulator interface,
   train a small parallel PPO baseline, archive all attempts, and publish one
   reproducible policy release.
3. **Evaluation and backend integration:** evaluate the frozen release, save
   manifests/trajectory, and expose run/artifact retrieval.
4. **Live demo:** generate seeded valid states, invoke the frozen policy,
   apply commands through the shared simulator, and show before/action/after.
5. **Scope expansion:** add approved occupancy coverage, longer/full-year
   evaluation, trajectory chunking, and richer dashboard or 3D playback.

---

## 12. Implementation — Data API MVP contract layer (Seungjae)

Added under these requirements as a separate module, `Backend/API/mvp_api.py`
(existing `api.py` behaviour is unchanged). It implements the data-API-owned
parts of this document on top of the existing simulator:

| MVP section | Implementation |
|---|---|
| §3 Shared state contract | `build_house_state()` returns `house-state-v1` objects (simulation / electricity / household / rooms with `hvac{mode,targetC,running}`), built from the authoritative simulator frames — never reconstructed independently. |
| §4 Batched inference | `POST /api/mvp/inference/batch` implements `inference-batch-v1`: one result per `requestId`, per-item errors (`invalid_observation`, `duplicate_request_id`) never discard other results, an unsupported `policyVersion` fails the batch explicitly. Decisions use `policy-decision-v1` (`requestedState` + change-only `commands`). |
| §7 Scenario / feature access | `GET /api/mvp/scenarios` returns scenario metadata (`id, name, category, description`) and one-day summaries; `GET /api/mvp/features` returns the feature catalog; `GET /api/mvp/features/vector` returns one room's feature vector in catalog order. |
| §7/§8 Demo step | `POST /api/mvp/demo/step` validates commands with the same validator as `api.py`, applies them through the simulator, and returns `demo-step-v1` with the exact input state, the decision, the validation outcome, and the resulting state. Rejected commands are recorded, never coerced. |
| §8 Seeded demo | Demo states use a fixed date (2026-01-15) and a deterministic temperature profile (seed 42). No live or external data source is used, and the same state + deterministic policy always produces the same decision. |

The policy served is the deterministic rule-based baseline
`rule-baseline-mvp-001` (occupied → normal setpoint, empty room in an
occupied house → 2 °C setback, empty house → 16 °C away floor — raised
from the simulator's 15 °C Appendix D envelope to the shared validator
minimum; see the second follow-up below). It only
proposes a requested state; the simulator owns all physical outcomes.

Run it with `python3 mvp_api.py` (port `MVP_API_PORT`, default 8138).
Tests: `python3 -m unittest test_mvp_api` in `Backend/API`.

Still open (owned by other sections of this document, not by the data API):
run/artifact manifest storage (§5–§7), the PPO policy release (§5), and the
frontend session channel (§7–§8).

**Follow-up (team requests, same PR):** `POST /api/mvp/demo/run` runs the
whole loop in one call — body `{scenario, seed, from, count}` returns a
batch of chained steps (`demo-run-v1`): each step's decision is computed
from the state produced by the previous steps' applied commands, and every
step includes the simulator outcome (energy by type, total kWh, cost
increment in CAD, per-room comfort) alongside — never inside — the
house-state-v1 observation. The seed now has defined effects, reported in
every run response as `seedEffects`: it selects the start date
(2026-01-01 + seed mod 28 days) and the weather profile per date;
occupancy stays scenario-defined (Appendix D) and is affected only
indirectly through the start date's weekday/weekend. `demo-step-v1`
responses also carry the same outcome block.

**Follow-up 2 (frontend integration review, same PR):** `demo-run-v1`
responses now report `totalSteps` (168) and `done` so the frontend can
page a run without assuming its length. A run request accepts an
optional `startDate` (YYYY-MM-DD) for season selection; it overrides
the seed-derived start date, which is reported back as `startDateSource`.
Each run response carries a whole-run `summary`: energy by type
(lighting / heating / cooling / base load), total kWh, energy cost, and
a bill total that includes the $20.08 fixed monthly charge
(`fixedChargeIncluded: true`). Rejected steps now return `nextState`
equal to the step's state and the unmodified step's `outcome` (never
null), and `validation.failedCommands` identifies each failing command.
Steps are chained across midnight: a day's final indoor temperatures
seed the next day (`simulate_day` gained an optional `initial_t_in`).
`GET /api/mvp/state` and `POST /api/mvp/demo/step` accept `seed` and
`startDate` instead of always using the seed-42 day. Demo responses
(`demo-step-v1`, `demo-run-v1`) are labelled with `demo: true` and a
`dataNotice` stating the data is simulated. `GET /api/mvp/policies`
lists policy versions and labels for a picker, each decision carries a
short `rationale`, and `/health` lists the `demo-run-v1` schema.
One deliberate deviation to confirm with the training team: the
baseline policy's away target is 16 °C (the validator minimum,
`SETPOINT_RANGE` in `api.py`), not the simulator's 15 °C Appendix D
freeze-protection envelope — a 15 °C command is outside the published
validator range and was rejected at every away step. Whether the away
floor or the validator minimum should move is an open decision
(§10 items 3 and 5).
