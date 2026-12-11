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
| Simulator reset/step interface | **Partial** | Simulator/environment owns and maintains it; Backend confirms shared boundary | Gymnasium adapter and authoritative transition validation |
| Simulation time step | **Partial** | Simulator/environment; Backend contract owner | Adapter configuration, transition cadence, reward timing |
| Application state and policy observation | **Partial** | Backend and Simulator/environment | State validation, observation mapper, PPO observation space |
| Action constraints and command semantics | **Partial** | Internal `action-space-v1` approved; Backend and Simulator/environment confirm public contract | Public command adapter, validation, authoritative integration |
| Occupancy profiles | **Partial** | Simulator/environment; Backend and project team for assignment and policy visibility | Approved schedules exist; profile assignment/versioning, seeded variation, and visibility remain open |
| Comfort and safety limits | **Partial** | Project team approves; Simulator/environment defines and enforces simulator behavior | Reward calculation, safety tests, valid training outcomes |
| Training reward | **Partial** | Simulator/environment owns scalar reward; project team approves open criteria/version; Training consumes and records it | Simulator reward output, diagnostics, baseline training |
| Development-only baseline permission | **Partial / ambiguous** | Evaluation team and project team; Training supplies the proposed run plan | Whether an initial PPO experiment may start before final evaluation decisions |

## Detailed findings

### 1. Simulator reset/step interface

**Assessment: Partial; MVP now specifies the required boundary shape, but the
authoritative implementation and concrete interface contract are not supplied.**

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

For local development, [`src/env/mock_simulator.py`](src/env/mock_simulator.py)
provides a deterministic, explicitly provisional simulator double. Its seeded
state and simple transition heuristics support Gymnasium and observation-mapper
development only. It does not resolve this missing dependency and must not be
used as the authoritative simulator for training, evaluation, or demo.

**Still requiring confirmation:** The maintained simulator/package; concrete
command and info schemas; reset-option/scenario behavior; simulation cadence;
natural terminal conditions; truncation/horizon ownership; and failure
semantics, including whether state/time can change when a step fails. The
current `AuthoritativeSimulator` protocol still types both results as `Any`,
and the mock is not authoritative.

**Responsible:** Simulator/environment owns and maintains the simulator.
Backend owns public command validation and session orchestration and confirms
the shared boundary. Individual maintainers are not named.

**Question to unblock:** “Please publish the maintained implementation and
confirm command/state/info schemas, allowed reset options, cadence, terminal
conditions, truncation/horizon rules, and error/rollback semantics against
MVP §2.”

**RL dependency:** The adapter shape can be built against the MVP interface,
but authoritative integration and episode-boundary validation remain blocked
until the concrete interface and implementation are confirmed and delivered.

### 2. Simulation time step

**Assessment: Partial; no approved value.**

**What the documents define:** `MVP_REQUIREMENTS.md` section 3 includes
`simulation.timeStepMinutes`, but calls the sample value an example to confirm.
Section 10, decision 2 leaves the time step open. The
[API README](../API/README.md#features) describes hourly playback and
evaluation, and [evaluation/required_data.md](../../evaluation/required_data.md)
records `time_step_minutes: 60`; these describe the current API/evaluation
working setup, not an MVP-approved RL time step. The
[evaluation README, “Settings used in these files”](../../evaluation/README.md#settings-used-in-these-files)
also marks its one-hour value as proposed pending approval.

**Responsible:** Simulator/environment team determines the simulator cadence;
Backend must use and expose the same value in the shared state.

**Question to unblock:** “What simulation time step, in minutes, is approved
for the authoritative simulator and for training? Is it fixed or configurable,
and does one Gymnasium step always advance exactly one such interval?”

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

**Assessment: Partial; the 15 °C minimum indoor-temperature safety limit is
approved, but comfort bands, other safety requirements, and simulator
enforcement details remain open.**

**What the documents define:** MVP section 10, decision 5 leaves occupied,
sleeping, unoccupied, and whole-house-away comfort/safety limits open except
for the approved 15 °C minimum indoor temperature, which applies to all four
scenarios.
MVP sections 2 and 4 assign physical safety and state enforcement to the
Simulator/environment and prohibit the policy from directly setting physical
state.

The API prototype uses a 15 °C away setpoint, matching the approved minimum
numerically, and a 2 °C unoccupied-room setback. It does not guarantee that
actual indoor temperatures stay at or above 15 °C in all scenarios, so it must
not be treated as enforcement of the authoritative simulator contract. The [evaluation README,
“Settings used in these files”](../../evaluation/README.md#settings-used-in-these-files)
proposes 20–23 °C awake and 17–20 °C sleeping; those comfort assumptions remain
unapproved and do not override the 15 °C safety minimum.

**Responsible:** Project team approves comfort/safety criteria; the
Simulator/environment team defines and enforces them in the authoritative
simulator. Training implements no independent safety limits.

**Question to unblock:** “What comfort bands apply to occupied-awake,
occupied-asleep, unoccupied-room, and whole-house-away states? What additional
absolute temperature/device safety limits apply, and how must the simulator
enforce the approved 15 °C minimum and other approved limits? Which conditions
count as discomfort for reward calculation?”

**RL dependency:** Blocks approved discomfort penalties, safety/action
validation tests, and training against the same physical constraints used by
evaluation and demo.

### 7. Training reward

**Assessment: Partial; the aggregate calculation is specified, but the raw
component calculations and reward version are not approved. The MVP-approved
weights, scales, component slots, and no-clipping rule are settled; six
component/interface decisions below still need confirmation. The activity
schedules themselves are approved in MVP section 3; profile assignment and
exposure remain open as described in section 5 above.

**Confirmed by MVP:** Section 5 specifies a negative weighted-sum structure
with four components: discomfort, energy cost, lighting, and equipment
switching. It approves weights of 1.0, 0.3, 0.5, and 0.1 respectively, scales
of 2 °C·h, 1 CAD, 1 room-hour, and 2 starts respectively, division by those
scales, and no clipping. Lighting need is defined by room occupancy and
awake/asleep activity. Section 3 approves the initial activity and occupancy
schedules. The 15 °C minimum is a simulator safety constraint, not a comfort
target or reward term. Invalid actions fail before a simulator step and
produce no transition reward; any separate invalid-action penalty remains
open.

**Calculation to carry forward (aggregate only):**

```text
reward_t = -(
    1.0 * (discomfort_penalty_t / (2 °C·h))
    + 0.3 * (energy_cost_t / (1 CAD))
    + 0.5 * (lighting_penalty_t / (1 room-hour))
    + 0.1 * (equipment_switching_penalty_t / (2 starts))
)
```

Each term is the corresponding raw component for simulator time step `t`,
divided by its approved scale. Do not clip the normalized terms. This records
the MVP's approved aggregation, weights, and scales; it does not define how
the raw components are calculated. Keep the four values separately
inspectable. Do not add a separate kWh or invalid-action term to this formula.
Invalid actions fail before a simulator step; any separate invalid-action
penalty remains unresolved.

**Existing implementation:** `SmartHomeEnv` accepts a reward callback with
`(next_state, command, step_result)` inputs; without it, it uses a reward
supplied by the simulator or the provisional neutral `0.0` fallback. The mock
has no reward, energy, cost, comfort, safety, or awake/asleep model. The API
prototype reports per-step energy, cost increments, and occupied-room
comfort scores; `api.py` also aggregates HVAC starts per day. Those outputs
and calculations are prototype behavior, not approved reward definitions or
the authoritative RL simulator. The API comfort score uses its own 20–23 °C
band and must not be treated as the approved discomfort formula. The current
environment config still labels its reward schema as not approved.

The [RL Agent guidance, “Physics and Reward Function Rules”](AGENTS.md#8-physics-and-reward-function-rules)
requires descriptive component names, approved criteria, and separately
inspectable diagnostics. The MVP requires a reward version and run records
that distinguish training reward from evaluation metrics.

#### Reward decision 1: discomfort and occupancy priorities

- **MVP confirms:** Discomfort is measured in °C·h with an approved 2 °C·h
  scale and weight 1.0. The simulator owns physical temperatures and
  reward-relevant state. The 15 °C minimum applies as safety in every
  occupancy scenario; it is not itself a comfort target.
- **Existing implementation:** The API prototype's `comfort_score` uses a
  20–23 °C band and scores occupied rooms only. `architecture.md` lists awake
  and sleeping bands as assumptions, not approved criteria. The mock does not
  calculate comfort or model sleep/activity.
- **Still missing:** Approved comfort criteria for awake, sleeping,
  unoccupied, and whole-house-away states; how these states are selected and
  aggregated into the approved unit.
- **Recommendation:** Define discomfort from authoritative indoor
  temperatures and the approved activity/occupancy context. Confirm every
  applicable band and the treatment of unoccupied/away rooms before deriving
  the component. Do not reuse the API score or turn the safety minimum into a
  comfort target.
- **Confirm with:** Project decision-makers approve comfort criteria;
  Simulator/environment confirms the transition-aligned temperature and
  activity context it can supply.

#### Reward decision 2: lighting penalty

- **MVP confirms:** Lighting need is based on a room being occupied while its
  occupants are awake. Wake/sleep and room-occupancy schedules are approved.
  The scale is 1 room-hour and the weight is 0.5.
- **Existing implementation:** The API prototype uses `light_hours` plus
  occupancy, not the MVP's awake-state rule. The mock has light state and
  occupancy but no awake/asleep context or lighting energy.
- **Still missing:** Which deviations from lighting need are penalized,
  whether missed and unnecessary lighting receive the same treatment, and
  how the per-room penalty is aggregated over a transition.
- **Recommendation:** Base this component on actual light state and the
  simulator's approved current occupancy/activity context. Ask the project
  team to specify which mismatch cases count and how they contribute; do not
  substitute the API's `light_hours`.
- **Confirm with:** Project decision-makers approve penalty semantics;
  Simulator/environment supplies actual light state and profile/activity
  context.

#### Reward decision 3: energy and cost boundary

- **MVP confirms:** Energy cost is measured in CAD per time step, with a
  1 CAD scale and 0.3 weight. Energy use and reward-relevant outcomes belong
  to the simulator. The proposed reward has no separate energy-kWh component.
  Price is policy-visible only if cost-aware control is approved.
- **Existing implementation:** The API prototype reports per-step kWh by
  energy type and a cost increment; its whole-run summary also includes a
  fixed monthly charge. The mock samples a price but returns no energy or
  cost.
- **Still missing:** Which measured loads enter reward cost, how tariff
  changes align with a simulator transition, and whether any fixed charges
  belong in this training component.
- **Recommendation:** Prefer an authoritative per-transition cost outcome, or
  agree the inputs and tariff integration needed to derive one. Keep total
  kWh available as a diagnostic; do not silently use a whole-run bill or
  include fixed charges without approval.
- **Confirm with:** Simulator/environment and Backend agree on energy/cost
  fields and units; project decision-makers approve the cost boundary.

#### Reward decision 4: equipment switching

- **MVP confirms:** The component is measured in starts, with a scale of
  2 starts and a weight of 0.1.
- **Existing implementation:** The API prototype counts HVAC running
  off-to-on transitions and returns a daily aggregate. The mock updates
  `hvac.running` but emits no start events. `observation-v1` contains only
  current running state, not event history.
- **Still missing:** What equipment is included, what event qualifies as a
  start, and whether events must be counted individually within each
  transition.
- **Recommendation:** Have the simulator report actual start events at the
  reward interval. Approve whether this means HVAC starts only and how other
  equipment or mode changes are handled; do not infer starts from policy
  commands alone.
- **Confirm with:** Simulator/environment defines and reports physical
  events; project decision-makers approve which events count.

#### Reward decision 5: transition timing and attribution

- **MVP confirms:** Reward is per time step; discomfort uses °C·h, lighting
  uses room-hours, and cost uses the step's energy and price. All training,
  evaluation, and demo use the same authoritative simulator.
- **Existing implementation:** The API prototype advances hourly. The mock
  defaults to 60 minutes but allows configuration and is explicitly
  non-authoritative. `SmartHomeEnv` calls its reward callback with the next
  state, command, and step result, but not the previous state as a separate
  argument.
- **Still missing:** The authoritative cadence, interval boundaries, which
  state/activity snapshot applies to each component, and how interval
  quantities/events are returned.
- **Recommendation:** Define one reward for one authoritative simulator
  transition and have the simulator return its duration plus the
  transition-aligned outcomes/context needed by each component. Do not assume
  the API/mock hourly cadence or choose pre-step/post-step aggregation
  without agreement.
- **Confirm with:** Simulator/environment defines cadence and transition
  outputs; Backend aligns the shared interface; Training confirms the reward
  callback receives the required data.

#### Reward decision 6: reward version and invalid actions

- **MVP confirms:** Simulator/environment owns and determines the scalar
  reward (MVP §§2, 4); Training owns PPO and run records. Invalid PPO actions
  fail before stepping and produce no transition reward. A separate
  invalid-action penalty remains open.
- **Existing implementation:** `SmartHomeEnv` accepts a reward callback or
  simulator-supplied reward and otherwise uses a provisional neutral `0.0`;
  the mock supplies no reward. This is development-only. The architecture
  now follows the MVP reward-ownership boundary.
- **Still missing:** Approved component calculations and reward version,
  simulator reward diagnostics/fields, and any separate invalid-action
  treatment.
- **Recommendation:** Simulator/environment produces the scalar from the
  approved reward definition and returns it with each valid transition.
  Preserve fail-fast invalid-action behavior; do not calculate a competing
  scalar in the RL adapter or add a penalty unless approved.
- **Confirm with:** Project decision-makers approve remaining component
  criteria/version; Simulator/environment documents scalar and diagnostics;
  Backend aligns the step result; Training records the version and metrics.

**Training dependency:** MVP section 10, decision 6 requires the component
calculations and reward version before baseline training. The approved
weights/scales do not unblock training by themselves. Reward implementation
must wait for these decisions and authoritative simulator outcomes. The
development-only training permission remains separately **Partial /
ambiguous** under section 8.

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
  `src/env/observation_mapper.py` belongs to the RL Agent/training team.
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

1. **Simulator/environment + Backend:** What is the versioned simulator
   reset/step contract and approved time step? Include seed/reset semantics,
   action input, returned state/outcomes, and episode termination.
2. **Backend + Simulator/environment:** What exact `house-state-v1` schema is
   approved, and which fields—including electricity price—are visible to the
   policy?
3. **Backend + Simulator/environment:** What public action/command constraints
   are approved, including target bounds/increments, required fields,
   command-update semantics, and duplicate/conflict handling?
4. **Simulator/environment + project team:** Which occupancy profiles,
   schedules, versions, seeded variation, and policy visibility rules are
   approved?
5. **Project team + Simulator/environment:** What comfort bands and absolute
   safety limits apply to each occupancy/sleep state, and how does the
   simulator enforce them?
6. **Project team, with Simulator/environment input:** What are the exact
   reward component definitions, weights, normalization, invalid-action
   treatment, and reward version?
7. **Evaluation + project team:** Can a development-only baseline proceed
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
  occupancy schedule, comfort limit, or reward weight.
- Review current dependencies and package structure; keep the source modules
  as placeholders until the contract prerequisites are approved.

Do not treat API/evaluation prototype values as approval, finalize or train
against a PPO action space, implement reward values, or report a development
run as formal evaluation while the corresponding decisions remain open.
