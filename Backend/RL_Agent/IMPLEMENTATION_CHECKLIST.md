# Smart Home RL Implementation Checklist

Status assessed: 2026-12-10

This checklist follows the authoritative [MVP requirements](../../MVP_REQUIREMENTS.md).
Items marked **OPEN** or **BLOCKED** are decisions or deliverables that must
not be filled in with prototype assumptions. The RL Agent must use the same
authoritative simulator as evaluation and the live demo; it must not
reimplement its physical transitions.

## Current status

- [x] **Gymnasium foundation implemented.** `SmartHomeEnv` provides
  `__init__()`, `reset()`, `step()`, configurable observation/action/reward
  hooks, an initial simulator protocol, and YAML configuration loading.
- [x] **Foundation validation with a fake simulator.** The project test suite
  passed 64 tests, including Gymnasium `check_env()`, observation validation,
  sampled/invalid placeholder actions, reset/termination/truncation behavior,
  seed forwarding, mapper validation, and separation of the observation from
  simulator `info`.
- [ ] **Not yet an operational smart-home environment.** The default
  observation is a one-element `float32` vector; the default action space is
  `Discrete(1)`; the default action translator is identity; and no authoritative
  simulator implementation is connected. An explicitly configured development
  environment can use the mock, `ObservationMapper`, action decoder, and
  `action-space-v1`; this remains provisional and is not an authoritative
  training integration.

## 0. Contract alignment — prerequisite

- [ ] **Approve shared state and observation inputs.** Backend and
  Simulator/environment owners: agree the versioned `house-state-v1` fields,
  canonical room IDs, units, types, optionality, timestamp/time-step fields,
  and whether electricity price is policy-visible.
- [ ] **Approve the simulator boundary.** Simulator/environment and Backend:
  document the authoritative `reset`/`step` contract, including seed and
  scenario handling, action input, returned state and reward-relevant
  outcomes, termination/truncation, and error behavior.
- [ ] **Approve simulation cadence.** Simulator/environment and Backend:
  confirm the discrete time step and whether each environment step advances
  exactly one interval.
- [ ] **Approve policy actions and public command behavior.** Backend and
  Simulator/environment: confirm allowed lighting/HVAC controls, mode rules,
  setpoint range/increment, complete desired-state versus changed-command
  semantics, and handling of duplicate/conflicting commands.
- [ ] **Approve occupancy and policy visibility.** Simulator/environment,
  Backend, and project decision-makers: publish versioned occupancy profiles
  and schedules; confirm any seeded variation and whether planned occupancy is
  excluded from policy inputs.
- [ ] **Approve comfort and safety criteria.** Project decision-makers and
  Simulator/environment: specify applicable comfort bands and absolute safety
  limits; the simulator implements and enforces physical safety constraints.
- [ ] **Approve reward criteria.** Project decision-makers, informed by
  Simulator/environment outcomes: define component calculations, weights,
  normalization, invalid-action treatment, and a reward version.
- [ ] **Resolve development-training permission.** Evaluation and project
  decision-makers: clarify whether an explicitly development-only PPO run may
  precede final evaluation decisions, and how it is separated from formal
  results.

## 1. Gymnasium foundation — implemented; simulator validation pending

- [x] Implement the `SmartHomeEnv` lifecycle and its separate observation,
  action, reward, and termination interfaces.
- [x] Test a complete opt-in development episode with
  `MockSimulator`, `ObservationMapper`, `decode_action`, and the documented
  `MultiDiscrete` action space through the existing injection points.
- [x] Load and validate environment settings from
  [`configs/smart_home.yaml`](./configs/smart_home.yaml).
- [x] Test the Gymnasium API using a deterministic fake simulator.
- [ ] Replace placeholder observation/action dimensions and bounds only after
  their contracts are approved.
- [ ] Re-run API and lifecycle validation against the authoritative simulator
  once its interface and implementation are available.

## 2. Observation mapper — implemented; simulator validation pending

- [x] Agree the mapper's module location and ownership. The mapper is owned by
  the RL Agent/training team at
  [`src/env/observation_mapper.py`](./src/env/observation_mapper.py). It converts
  the authoritative simulator state into the approved numerical policy
  observation. `SmartHomeEnv` calls it but does not contain mapping logic.
- [x] Define a versioned RL numeric observation schema and deterministic
  feature ordering from the selected current-state fields in
  [`src/schemas/observation-v1.md`](./src/schemas/observation-v1.md).
- [x] Include the selected current policy inputs and exclude future occupancy
  and evaluation-only values from the policy vector.
- [x] Implement explicit source schema/version/value validation; reject
  missing, unsupported, or invalid required values rather than filling them.
- [x] Define and test normalization/preprocessing. The mapper accepts fixed
  training statistics and applies the same transformation without updating
  those statistics.
- [ ] Persist normalization statistics with the corresponding trained policy
  and verify their use in evaluation and inference.
- [x] Test feature order, shape, dtype, validation bounds, invalid inputs, and
  exclusion of future/evaluation fields. The mapper is also tested through the
  `SmartHomeEnv` observation-builder callback.

**Remaining dependency:** validate the mapper against the finalized shared
`house-state-v1` contract and authoritative simulator. The RL-owned
`observation-v1` is defined and implemented, but exact upstream field
types/optionality and simulator integration remain pending under Contract
alignment.

## 3. Action decoder — development integration implemented; public integration pending

- [x] Agree and version the PPO-internal `action-space-v1` Gymnasium
  `MultiDiscrete` schema in
  [`action-decisions.md`](./action-decisions.md). Confirm compatibility with
  installed Stable-Baselines3 2.9.2 using the exact six-component space.
- [x] Implement deterministic conversion from raw PPO action plus current
  house state to the internal requested state and command proposal in
  [`src/decode/action_decoder.py`](./src/decode/action_decoder.py).
- [x] Ensure decoded commands control lighting/HVAC only; preserve the raw
  action; reject invalid actions explicitly; do not silently clamp or coerce.
- [x] Produce the complete internal requested control state and changed-only
  commands; represent an HVAC-off target internally as `None` and omit
  `targetC` from its command.
- [x] Test both rooms, mappings, setpoint boundaries, invalid actions, no-ops,
  and that only one command is emitted per changed control.
- [x] Wire the decoder and observation mapper into an opt-in `SmartHomeEnv`
  using the replaceable mock interface and explicit `MultiDiscrete` action
  space; test action trace, observations, reward separation, and episode
  truncation.
- [ ] Confirm the public off-target representation and command requiredness,
  and align duplicate/conflicting-command handling with Backend owners.

**Remaining dependency:** public decision/command approval, HVAC target
requiredness and public off-mode representation, duplicate/conflict and
idempotency rules, and confirmation of the authoritative simulator boundary.
The decoder is wired through an explicitly configured development environment
and mock; the default environment remains a placeholder, and the integration
has not been validated against the authoritative simulator.

## 4. Reward implementation — pending reward approval

- [ ] Implement only the approved reward formula and version.
- [ ] Calculate each approved component separately from authoritative
  simulator outcomes using descriptive names for components and weights.
- [ ] Keep training reward distinct from simulator state and evaluation
  metrics; do not train on unapproved comfort, energy, or safety assumptions.
- [ ] Test component calculations, units, edge cases, and any approved
  invalid-action treatment.

**Blocked by:** approved comfort/safety criteria, reward-relevant simulator
outcomes, component definitions, weights, normalization, and reward version.

## 5. Authoritative simulator integration and environment validation

- [x] Provide a deterministic, explicitly provisional mock simulator at
  [`src/env/mock_simulator.py`](./src/env/mock_simulator.py) for local
  Gymnasium and observation-mapper development. Its interface and assumptions
  are not authoritative and do not satisfy simulator integration.
- [ ] Obtain the shared simulator implementation/package and its maintained,
  versioned interface. The current `AuthoritativeSimulator` protocol is only
  an initial connection point, not confirmation of the final contract.
- [ ] Connect `SmartHomeEnv` to the shared simulator; do not duplicate
  transitions, occupancy schedules, thermostat/device dynamics, energy use,
  or safety rules in the RL Agent.
- [ ] Verify seeded reset, current-state observations, translated commands,
  next-state results, reward-relevant outcomes, and episode boundaries against
  the real simulator.
- [ ] Run Gymnasium checks and deterministic/reproducibility tests against the
  real simulator; retain fake-based tests as unit tests, clearly separate from
  integration tests.
- [ ] Verify the same simulator version and constraints are used for training,
  evaluation, and backend demo sessions.

**Blocked by:** Simulator/environment delivery of the authoritative
implementation and the approved reset/step/time-step contract.

## 6. PPO training — do not start with the current placeholders

- [ ] Confirm training inputs are approved and simulator-backed: observation
  mapper, action decoder, reward implementation, occupancy/scenario setup,
  safety behavior, and reproducible episode lifecycle.
- [ ] Resolve the development-only PPO permission question before treating an
  experiment as an allowed baseline.
- [ ] Implement PPO training configuration, seeds, metrics, and experiment
  tracking.
- [ ] Archive every attempt, including failures and interruptions, with
  configuration, code/dependency versions, schema/reward versions, seeds,
  metrics, and artifact references.
- [ ] Preserve checkpoints and matching observation-normalization data; do
  not overwrite earlier attempts.
- [ ] Package a selected policy with compatible observation/action metadata
  and inference requirements.

## 7. Evaluation and Backend integration — cross-team work

- [ ] **Evaluation team + project decision-makers:** approve evaluation
  horizon, metrics/scoring version, comparison baseline, matched conditions,
  and held-out seeds. Proposed values remain unapproved until confirmed.
- [ ] **RL Agent:** evaluate a frozen policy in one environment per run under
  recorded seeds/scenarios; save manifests, metrics, chronological
  trajectories, and partial results on failure.
- [ ] **Backend:** define and implement ingestion/indexing and retrieval for
  training/evaluation run manifests, metrics, artifacts, and trajectories.
- [ ] **Backend + Simulator/environment:** own evaluation/demo session
  orchestration and invoke the policy and shared simulator internally; do not
  require a frontend inference request per simulation step.
- [ ] Verify per-state traces correlate the observation, raw action, decoded
  commands, validation/application result, and resulting simulator state.

**Blocked by:** a usable frozen policy and approved evaluation protocol;
backend work also depends on agreed run/artifact and session boundaries.

## 8. Live demo and Frontend integration — later milestone

- [ ] **Backend + Simulator/environment:** create reproducible valid seeded
  states from approved scenarios and run the policy/simulator loop.
- [ ] **Backend:** deliver session-level controls and per-step or appropriately
  sampled updates with exact state/action/result correlation.
- [ ] **Frontend:** provide session controls and present state, policy
  decision, accepted/applied commands, next state, and errors; do not invoke
  the policy once per simulator step.
- [ ] Verify deterministic reproduction for the same policy, state, and seed
  when deterministic inference is selected.

## 9. Scope expansion — after MVP acceptance

- [ ] Add only approved occupancy coverage and scenario variation.
- [ ] Extend evaluation horizon (including full-year runs if approved), support
  trajectory chunking, and add richer dashboard/playback features as agreed.

## Training gate

**Do not begin useful PPO training with the current one-action placeholder and
fake simulator.** Training becomes meaningful only after the policy observes
approved features, selects approved lighting/HVAC controls, receives an
approved reward, and changes state through the authoritative simulator.
Formal baseline/evaluation claims additionally require the approved evaluation
protocol.
