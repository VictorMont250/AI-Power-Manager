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
| Simulator reset/step interface | **Missing** | Simulator/environment; Backend for its application/session boundary | Gymnasium adapter and environment stepping |
| Simulation time step | **Partial** | Simulator/environment; Backend contract owner | Adapter configuration, transition cadence, reward timing |
| Application state and policy observation | **Partial** | Backend and Simulator/environment | State validation, observation mapper, PPO observation space |
| Action constraints and command semantics | **Partial** | Backend for shared command contract; Simulator/environment for accepted controls and safety | PPO action space, action decoder, action validation |
| Occupancy profiles | **Partial** | Simulator/environment; Backend and project team for policy visibility | Reset/scenario generation, reproducibility, observation fields |
| Comfort and safety limits | **Partial** | Project team approves; Simulator/environment defines and enforces simulator behavior | Reward calculation, safety tests, valid training outcomes |
| Training reward | **Partial** | Project team approves criteria; Simulator/environment provides outcomes; Training implements | Reward function, diagnostics, baseline training |
| Development-only baseline permission | **Partial / ambiguous** | Evaluation team and project team; Training supplies the proposed run plan | Whether an initial PPO experiment may start before final evaluation decisions |

## Detailed findings

### 1. Simulator reset/step interface

**Assessment: Missing.**

**What the documents define:** The MVP establishes that one authoritative
simulator is used for training, evaluation, and demo, and that it owns state
transitions and outcomes ([MVP sections 1–2](../../MVP_REQUIREMENTS.md)).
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

**Responsible:** Simulator/environment team owns the simulator per MVP
section 2. Backend owns the application/session loop and integration boundary.
The documents do not name the individual who will publish the interface.

**Question to unblock:** “What versioned interface will the authoritative
simulator expose for `reset` and `step`? Please specify reset inputs (including
seed, approved scenario/profile, and initial-state handling), the action input,
the returned next state and reward-relevant outcomes, episode termination and
truncation signals, and error behavior. Which team will publish and maintain
that interface for Training?”

**RL dependency:** The Gymnasium adapter cannot correctly implement
`reset()`/`step()`, vectorized environments, or episode boundaries until this
interface is defined.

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
set physical state or evaluation outputs. The proposed
`policy-decision-v1` shape describes a complete `requestedState` and
changed-controls-only `commands`, with an empty list meaning no changes.
However, the MVP explicitly says this convention still requires team
approval and a decision on idempotency and duplicate/conflicting commands.
It now also specifies that any invalid command rejects the complete action:
none of its commands apply and simulator state/time do not advance. The exact
action encoding, HVAC target range, and increments are open in sections 4 and
10.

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
enforcement. Training selects an internal PPO representation only after those
external constraints are approved.

**Question to unblock:** “Please approve the public command schema and exact
semantics: canonical rooms, allowed HVAC modes, whether `targetC` is required
for each mode, valid target bounds/increments, and how complete
`requestedState` maps to changed-only commands. Are duplicate or conflicting
commands rejected, ordered, or resolved another way, and what are the
idempotency rules? Which PPO action encodings are supported by the selected
algorithm?”

**RL dependency:** Blocks final Gymnasium action-space dimensions, action
encoder/decoder, command-conversion tests, and policy training against
deployable commands. Keep the PPO action space provisional until resolved.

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

**Assessment: Partial; a proposed structure exists, but no executable reward
definition is approved. The lighting-need condition and awake/asleep states
are approved, but the activity schedule and penalty calculation remain open.**

**What the documents define:** MVP section 5 gives a proposed weighted
structure for discomfort, energy cost, lighting, and equipment switching.
Normalization scales are approved: discomfort 2 °C·h, energy cost 1 CAD,
lighting 1 room-hour, and equipment switching 2 starts; each normalized
component is divided by its scale. Initial weights are approved: discomfort
1.0, energy cost 0.3, lighting 0.5, and equipment switching 0.1. Component
calculations, the awake/asleep schedule for lighting need, and reward version
remain open. Lighting is needed when a room is occupied and its occupants are
awake. Clipping normalized components is not allowed in the initial reward
version. The API has per-room `light_hours` schedules, but these are prototype
behavior and do not define the approved lighting-need criteria.
MVP section 2 assigns reward-relevant outcomes to the Simulator/environment;
section 10, decision 6 requires the reward decisions before baseline training.

The [RL Agent guidance, “Physics and Reward Function Rules”](AGENTS.md#8-physics-and-reward-function-rules)
requires descriptive code names and approved criteria. The initial weights
and normalization scales above are approved. A legacy invalid-command penalty
of 1.0 is not included in the MVP formula, and invalid-action reward treatment
remains open.

**Responsible:** Project team approves the criteria and trade-offs.
Simulator/environment provides the authoritative outcomes and units.
Training implements and logs the approved reward; it does not unilaterally
choose the physical criteria or weights. No individual approver is named.

**Question to unblock:** “For each proposed component, what exact per-step
calculation, units, and aggregation are approved? Should invalid policy
actions or rejected commands contribute a reward penalty, and if so, how? What
reward version should identify this approved definition?”

**RL dependency:** Blocks the reward function, component diagnostics, reward
configuration, and any baseline training whose behavior is meant to represent
the agreed objective.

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
