# Training Decisions and Dependencies

## Audit basis

The repository-root [`MVP_REQUIREMENTS.md`](../../MVP_REQUIREMENTS.md) is the
authoritative specification. This audit compares the tracked training
decisions with that document and the available API, evaluation, and RL Agent
documentation. Values in prototypes, drafts, examples, or documents that
explicitly call themselves proposed are evidence of current work, not approval
of a requirement.

No individual decision-makers are named by the MVP. Owners below are therefore
roles or teams from the project documents, not assignments to specific people.
The API Quick Start identifies Seungjae as the data/API contact; it does not
identify that person as the approver of shared MVP decisions.

Status meanings:

- **Complete:** an authoritative, sufficiently precise requirement is
  documented.
- **Partial:** the MVP or another document provides a boundary, example, or
  candidate value, but an approval or important detail is missing.
- **Missing:** the documents do not define the interface or requirement needed
  by Training.

## Decision summary

| Tracked decision | Assessment | Responsible role(s) | Main RL dependency |
|---|---|---|---|
| Simulator reset/step interface | **Complete contract / implementation pending** | Simulator/environment owns and maintains it; Backend confirms shared boundary | Gymnasium adapter and authoritative transition validation |
| Simulation time step | **60 minutes for Simulator and RL training** | Simulator/environment implementation; RL training configuration | Other evaluation/demo callers retain their own construction-time cadence setting |
| Application state and policy observation | **Partial** | Backend and Simulator/environment | State validation, observation mapper, PPO observation space |
| Action constraints and command semantics | **Partial** | Internal `action-space-v1` approved; Backend and Simulator/environment confirm public contract | Public command adapter, validation, authoritative integration |
| Occupancy profiles | **Partial** | Simulator/environment; Backend and project team for assignment and policy visibility | Approved schedules exist; profile assignment/versioning, seeded variation, and visibility remain open |
| Comfort and safety limits | **Partial** | Project team approves additional limits; Simulator/environment defines and enforces simulator behavior | Reward calculation, safety tests, valid training outcomes |
| Training reward | **Complete contract / implementation pending** | Simulator/environment owns scalar reward; Training consumes and records it | Simulator reward output, diagnostics, baseline training |
| Development-only baseline permission | **Partial / ambiguous** | Evaluation team and project team; Training supplies the proposed run plan | Whether an initial PPO experiment may start before final evaluation decisions |

## Detailed findings

### Training simulation cadence and episode horizon

The RL training environment uses a 60-minute simulator interval and a
168-step episode, representing one simulated week. These are configured in
[`configs/training_environment.yaml`](configs/training_environment.yaml) and
consumed by `rl_agent/train/offline_environment.py`. The factory passes the
interval to `SmartHomeSimulator` and supplies the episode limit through the
existing `reset(options={"max_episode_steps": N})` adapter path. PPO's
`total_timesteps` remains a separate aggregate training budget.

Evaluation/demo owners can independently choose another interval and episode
limit when constructing their simulator. This RL change does not modify their
configuration. The shared state schema already includes `timeStepMinutes`, so
the 60-minute value does not require a schema-version change.

`gamma` remains `0.99` in the checked-in PPO configs. Since it discounts per
decision, preserving the previous 15-minute discount rate at hourly decisions
would suggest approximately `0.9606` (`0.99 ** 4`). This is a recommendation
for a separately validated PPO configuration decision, not an automatic
hyperparameter change.

### 1. Simulator reset/step interface

**Assessment: Complete contract / implementation pending.** The MVP specifies
the authoritative five-result boundary, while the maintained implementation
and concrete command/info schemas remain to be supplied.

**What the documents define:** The MVP establishes that one authoritative
simulator is used for training, evaluation, and demo, and that the
Simulator/environment team owns its implementation, state transitions,
physical behavior, safety, energy, reward, and recorded next state
([MVP sections 1–2](../../MVP_REQUIREMENTS.md)). MVP section 2 now specifies
`reset(*, seed, options) -> (initial HouseStateV1, reset_info)` and
`step(validated_commands) -> (next HouseStateV1, reward, terminated, truncated,
step_info)`.
The [RL architecture, “Simulation and training”](architecture.md#simulation-and-training)
requires a Gymnasium adapter over that simulator. The
[Integration Contract Draft, sections 4–5](Integration_Contract_Draft_v1.md)
describes component responsibilities and a high-level communication flow,
but it is a draft and does not specify a callable simulator reset/step
interface.

The [API README, “API endpoints”](../API/README.md#api-endpoints) documents
one-step observation and command endpoints and hourly trajectories; it does
not document a persistent, seeded reset/step interface for a Gymnasium
adapter. It must not be assumed to be the authoritative simulator interface
without confirmation.

For local development, [`rl_agent/env/mock_simulator.py`](rl_agent/env/mock_simulator.py)
provides a deterministic, explicitly provisional simulator double. Its seeded
state and simple transition heuristics support Gymnasium and observation-mapper
development only. It does not resolve this missing dependency and must not be
used as the authoritative simulator for training, evaluation, or demo.

**Still requiring confirmation:** The maintained simulator/package; concrete
command and info schemas; scenario behavior; simulation cadence; explicitly
defined terminal conditions; and concrete error types. `max_episode_steps`
is approved as an optional reset option with a configured default and positive
integer validation. The configured horizon always returns `truncated=True`.
Invalid commands and failed transitions must not partially modify state or
advance simulation time. The current `AuthoritativeSimulator` protocol still
types both results as `Any`, and the mock is not authoritative.

**Responsible:** Simulator/environment owns and maintains the simulator.
Backend owns public command validation and session orchestration and confirms
the shared boundary. Individual maintainers are not named.

**Question to unblock:** “Please publish the maintained implementation and
confirm command/state/info schemas, scenario reset options, cadence, terminal
conditions, and error/rollback semantics against MVP §2.”

**RL dependency:** The adapter shape can be built against the MVP interface,
but authoritative integration and episode-boundary validation remain blocked
until the concrete interface and implementation are confirmed and delivered.

### 2. Simulation time step

**Assessment: Set for Simulator and RL training; external integration remains open.**

**What the documents define:** `MVP_REQUIREMENTS.md` section 3 includes
`simulation.timeStepMinutes`, but calls the sample value an example to confirm.
Section 10, decision 2 leaves the time step open. The
[API README](../API/README.md#features) describes hourly playback and
evaluation, and [evaluation/required_data.md](../../evaluation/required_data.md)
records `time_step_minutes: 60`; these describe the current API/evaluation
working setup, not an MVP-approved RL time step. The
[evaluation README, “Settings used in these files”](../../evaluation/README.md#settings-used-in-these-files)
also marks its one-hour value as proposed pending approval.

**Current setting:** Simulator and RL training use 60-minute steps and a
168-step RL episode. The Simulator remains configurable; Backend demo and
evaluation callers retain independent cadence settings.

**Remaining integration question:** Confirm how Backend demo and evaluation
callers configure and expose their independently selected cadence. One
Gymnasium step advances one configured interval.

**RL dependency:** Determines transition cadence, episode length in steps,
energy/cost aggregation, reward timing, and adapter configuration.

### 3. Application state and policy observation

**Assessment: Partial; the boundary is proposed, not frozen.**

**What the documents define:** `MVP_REQUIREMENTS.md` section 3 gives required
state information and an example `house-state-v1` shape, but exact field
names, types, units, optionality, room IDs, and price visibility are open.
It says price is agent-facing only if cost-aware control is approved.
`MVP_REQUIREMENTS.md` section 10, decision 1 also leaves schemas and units
open.

[evaluation/required_data.md, “House state”](../../evaluation/required_data.md#house-state-what-the-policy-sees-mvp-section-3)
repeats the example as a run-data contract, but uses `rooms.*.hvac.target`
where the MVP example uses `targetC`; it does not approve that divergence.
The same document keeps price conditional. The older
[Integration Contract Draft, section 2](Integration_Contract_Draft_v1.md)
proposes a different observation with additional fields, so it must not be
used to fill in MVP fields without approval. The
[API README, “Alignment with the team spec”](../API/README.md#alignment-with-the-team-spec-smart-house-team-scope-delivery-plan-v11)
documents its separate `obs-v1` schema, not the MVP `house-state-v1` contract.

**Responsible:** Backend owns validation/versioning of shared contracts;
Simulator/environment owns the state it produces. The MVP does not name
individual approvers.

**Question to unblock:** “Please approve the exact `house-state-v1` fields,
types, units, optionality, canonical room IDs, timestamp/time-zone rules, and
time-step representation. Is current electricity price included in the
policy-facing state? Which fields are policy inputs, and which remain
simulator-only? Confirm the field mapping from this application state to the
separately versioned numeric RL observation.”

**RL dependency:** Blocks state schema validation, observation mapping,
Gymnasium observation-space definition, normalization, and compatible model
release metadata.

### 4. Action constraints and command semantics

**Assessment: Partial; atomic invalid-action handling is defined, but the
action/command contract is not approved in full.**

**What the documents define:** `MVP_REQUIREMENTS.md` section 4 resolves that
the policy may request lighting and HVAC controls only; it must not directly
set physical state or evaluation outputs. The internal
`action-space-v1` encoding is approved in MVP §4, with fixed order, light/HVAC
mappings, and the 16–28 °C / 0.5 °C setpoint grid. The proposed public
`policy-decision-v1` shape describes a complete `requestedState` and
changed-controls-only `commands`, with an empty list meaning no changes.
However, the MVP explicitly says this convention still requires team
approval and a decision on idempotency and duplicate/conflicting commands.
It now also specifies that any invalid command rejects the complete action:
none of its commands apply and simulator state/time do not advance. Public
target requiredness, public target validation, and command semantics remain
open; the internal encoding and grid are approved.

The [API README, “Commands example”](../API/README.md#commands-example-35)
supports `set_light` and `set_hvac`, lists `off | heat | cool | auto`, and
documents an optional `targetC` with a 16–28 °C range. Those are current API
semantics, not an approved MVP action space. The
[evaluation required-data contract, “Policy decisions”](../../evaluation/required_data.md#policy-decisions-what-the-policy-returns-mvp-section-4)
also states 16–28 °C and an invalid-command reward penalty of 1.0; the MVP
does not approve those values, and its proposed reward formula does not
include an invalid-command term.

**Responsible:** Backend owns the shared public command contract and
validation. Simulator/environment owns accepted controls and safety
enforcement. The internal PPO representation is approved; Backend and
Simulator/environment must confirm public acceptance of decoded outputs.

**Question to unblock:** “Please approve the public command schema and exact
semantics: canonical rooms, allowed HVAC modes, whether `targetC` is required
for each mode, valid target bounds/increments, and how complete
`requestedState` maps to changed-only commands. Are duplicate or conflicting
commands rejected, ordered, or resolved another way, and what are the
idempotency rules? Which PPO action encodings are supported by the selected
algorithm?”

**RL dependency:** The internal action space and decoder are implemented.
Public command adaptation, target validation, and deployable simulator
integration remain blocked on the decisions above.

### 5. Occupancy profiles

**Assessment: Partial; initial wake/sleep and room-occupancy schedules are
approved. Profile assignment, versioning, seeded variation, and visibility
rules remain open.**

**What the documents define:** MVP section 2 assigns occupancy schedules to
the Simulator/environment. Section 3 prohibits future occupancy information
unless approved and consistently available. Section 10, decision 4 leaves
profile assignment/versioning, seeded variation, and policy visibility open.

[evaluation/canonical_scenarios.md, “Occupancy profiles”](../../evaluation/canonical_scenarios.md#canonical-evaluation-scenarios)
lists `routine`, `home`, and `travel` based on the data API, but those are not
defined or approved in the MVP. Its `routine` schedule (wake 06:30, away
08:00–17:00, etc.) also differs from the
[API Quick Start](../API/TEAM-QUICKSTART.md#parameters-you-can-change), which
describes weekday absence from 09:00–17:00. Neither should be treated as the
authoritative training profile without approval.

The approved wake/sleep times are Working weekday (07:00–23:00), Weekend
(09:00–00:00), and Stay-at-home (07:00–22:00), in the simulation's configured
local time zone. MVP section 3 also provides approved room-occupancy schedules
for those profiles. Profile assignment/versioning, seeded variation, and
policy visibility still require approval. The existing API `routine`, `home`,
and `travel` schedules remain prototype behavior and are not the approved
training schedules.

**Responsible:** Simulator/environment team owns schedules. Backend and the
project team must agree what occupancy information is exposed to the policy.
No individual decision-maker is named.

**Question to unblock:** “How are the approved profiles assigned and
versioned? May training sample among those profiles or vary schedules within
a profile, and if so, what variation is permitted? Which current
occupancy/activity fields may the policy observe, and may it observe planned
arrivals/departures?”

**RL dependency:** Blocks scenario reset/sampling, reproducible episode
generation, occupancy-related observation fields, and meaningful training
coverage.

### 6. Comfort and safety limits

**Assessment: Partial; the 15 °C minimum and its enforcement mechanism are
approved, while additional safety limits remain open.**

**What the documents define:** MVP section 10, decision 5 leaves additional
general comfort/safety limits open. The 15 °C minimum applies to occupied,
sleeping, unoccupied, and whole-house-away scenarios. The 20–23 °C and 17–20 °C
bands are approved specifically for the `reward-v1` discomfort component, not
as general comfort targets.
MVP sections 2 and 4 assign physical safety and state enforcement to the
Simulator/environment and prohibit the policy from directly setting physical
state. The approved enforcement is emergency heating when normal dynamics
would take a room below 15 °C. Emergency-heating energy and variable
electricity cost are included in interval measurements and reward, and the
intervention is recorded in simulator diagnostics.

The simulator distinguishes thermal output from electrical input:
`RoomDynamicsConfig.heating_power` is the HVAC thermal output, while
`SmartHomeSimulator.hvac_power_watts` is the HVAC electrical input. Thermal
energy is calculated from the room's thermal capacitance; runtime is thermal
energy divided by thermal output; electrical consumption is runtime multiplied
by electrical input power; tariff multiplication produces variable cost.

The API prototype uses a 15 °C away setpoint, matching the approved minimum
numerically, and a 2 °C unoccupied-room setback. It does not guarantee that
actual indoor temperatures stay at or above 15 °C in all scenarios, so it must
not be treated as enforcement of the authoritative simulator contract. The [evaluation README,
“Settings used in these files”](../../evaluation/README.md#settings-used-in-these-files)
proposes 20–23 °C awake and 17–20 °C sleeping. Those bands are approved for
the `reward-v1` discomfort component, but they are not general comfort targets
or additional safety limits.

**Responsible:** Project team approves additional comfort/safety criteria; the
Simulator/environment team enforces the approved 15 °C limit and any additional
limits in the authoritative simulator. Training implements no independent
safety limits.

**Question to unblock:** “What additional absolute temperature/device safety
limits apply beyond the approved 15 °C minimum?”

**RL dependency:** Additional limits, if approved, must be enforced by the
simulator and reflected in safety/action validation tests.

### 7. Training reward

**Assessment: Complete contract / implementation pending.** `reward-v1`
formulas, weights, scales, raw-component semantics, and version are approved
by the MVP. The authoritative simulator implementation remains to be delivered.

**Confirmed by MVP:** The simulator owns scalar reward calculation and returns
it in the authoritative five-result step contract. `reward-v1` uses discomfort,
energy cost, lighting mismatch, and equipment switching. It uses weights 1.0,
0.3, 0.5, and 0.1, scales 2 °C·h, 1 CAD, 1 room-hour, and 2 starts, division
by those scales, and no clipping. Invalid actions fail before the simulator
step and receive no reward penalty.

**Approved calculation:**

```text
reward_t = -(
    1.0 * (discomfort_penalty_t / (2 °C·h))
    + 0.3 * (energy_cost_t / (1 CAD))
    + 0.5 * (lighting_penalty_t / (1 room-hour))
    + 0.1 * (equipment_switching_penalty_t / (2 starts))
)
```

The raw components are:

- Discomfort: occupied-awake rooms use 20–23 °C; occupied-sleeping rooms use
  17–20 °C; unoccupied rooms contribute zero.
- Lighting mismatch: penalize both unnecessary lighting and missing lighting
  when a room is occupied and awake.
- Energy cost: actual variable electricity cost in CAD, excluding fixed
  charges.
- Equipment switching: count HVAC false-to-true running transitions; mode
  changes while already running are not starts.

The simulator calculates the scalar after each successful completed interval.
Keep the four raw components separately inspectable in diagnostics. Do not add
a separate kWh or invalid-action term. Changes require a new reward version.

**Existing implementation:** `SmartHomeEnv` currently supports a reward
callback and a provisional neutral fallback. The existing RL reward component
module may be used only for diagnostics or reporting; it must not calculate a
competing scalar reward. The authoritative simulator must produce the scalar
and return its interval measurements in `info`. The development mock remains
non-authoritative and lacks the required reward data.

The [RL Agent guidance, “Physics and Reward Function Rules”](AGENTS.md#8-physics-and-reward-function-rules)
requires descriptive component names, approved criteria, and separately
inspectable diagnostics. The MVP requires a reward version and run records
that distinguish training reward from evaluation metrics.

**Remaining open:** External integration cadence and transition-aligned
interval boundaries remain to be confirmed. The existing `SmartHomeEnv`
reward callback is development-only and must not become an alternate scalar
reward owner.

### 8. Development-only baseline permission

**Assessment: Partial / ambiguous; the MVP permits short reproducible
vertical-slice runs, but does not say whether they may be PPO baseline
training before all formal evaluation decisions are approved.**

**What the documents define:** MVP section 6 allows short reproducible runs
for a first vertical slice. Section 10 says evaluation horizon, metrics,
scoring version, baseline, and held-out seeds are required decisions before
baseline training. Section 11 places a small PPO baseline in the training
vertical slice before evaluation/backend integration. The
[evaluation README, “Workflow”](../../evaluation/README.md#workflow) says
open MVP decisions are approved before evaluation runs, but its settings
section also says assumptions must be agreed before baseline training. These
statements do not clearly distinguish a development experiment from a formal
baseline or evaluation run.

**Responsible:** Evaluation team defines the formal evaluation protocol;
project team resolves how MVP sections 6, 10, and 11 interact. Training
provides a proposed isolated development-run plan but does not approve the
evaluation protocol.

**Question to unblock:** “May Training run a clearly labeled,
development-only PPO experiment after the simulator, observation, action,
occupancy, safety, and reward inputs needed for that experiment are approved,
while final evaluation horizon, scoring version, baseline comparisons, and
held-out seeds remain open? If yes, what must be recorded, and how must those
results be kept separate from formal evaluation?”

**RL dependency:** Determines whether the first end-to-end PPO run can proceed
before the final evaluation protocol is fixed, or whether the team must wait
for every decision in MVP section 10.

## Decisions already resolved by the authoritative MVP

- The observation mapper location and ownership are resolved for the RL Agent:
  `rl_agent/env/observation_mapper.py` belongs to the RL Agent/training team.
  It converts the authoritative simulator state to the approved numerical
  policy observation; `SmartHomeEnv` calls the mapper without containing
  mapping logic.

These are boundaries the RL Agent can rely on; they do not close the open
details above:

- The same authoritative simulator is used for training, evaluation, and
  demo; the Simulator/environment owns state transitions and physical
  outcomes (MVP sections 1–2).
- Training owns PPO implementation; the simulator is not to be reimplemented
  in the RL Agent (MVP sections 1–2).
- The policy may control lighting and HVAC only; it cannot directly set
  physical state, occupancy, energy, bills, or comfort scores (MVP section 4).
- Evaluation-only scores, final bills, cumulative rewards, and unapproved
  future information must not be exposed as policy inputs (MVP section 3).
- Training reward and evaluation metrics must remain distinct, and every
  training attempt, including failures, must be archived (MVP sections 5–6).

## Prioritized questions to send

1. **Simulator/environment + Backend:** What is the approved simulation
   cadence and maintained simulator package? Include seed/reset semantics,
   interval boundaries, and concrete terminal conditions.
2. **Backend + Simulator/environment:** What exact `house-state-v1` schema is
   approved, and which fields—including electricity price—are visible to the
   policy?
3. **Backend + Simulator/environment:** What public action/command constraints
   are approved, including target bounds/increments, required fields,
   command-update semantics, and duplicate/conflict handling?
4. **Simulator/environment + project team:** Which occupancy profiles,
   schedules, versions, seeded variation, and policy visibility rules are
   approved?
5. **Project team + Simulator/environment:** What additional absolute
   temperature/device safety limits apply beyond the approved 15 °C minimum?
6. **Evaluation + project team:** Can a development-only baseline proceed
   before formal evaluation decisions are complete, and what separates it
   from formal results?

## Training tasks that can proceed without waiting

- Implement or strengthen tests and run/artifact record plumbing using the
  already specified metadata requirements in MVP section 5, without
  hard-coding unresolved schema values.
- Prepare configuration and validation scaffolding that reports unresolved
  required settings explicitly instead of supplying defaults.
- Plan the Gymnasium adapter and action/reward module boundaries; do not bind
  them to an assumed simulator API, observation shape, action space,
  occupancy schedule, or additional safety limit.
- Review current dependencies and package structure; keep only unresolved
  schemas and scenarios as placeholders.

Do not treat API/evaluation prototype values as approval, finalize or train
against a PPO action space, or report a development run as formal evaluation
while the corresponding decisions remain open. `reward-v1` may be implemented
from the approved contract without inventing a new formula or version.
