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
  passed 139 tests, including Gymnasium `check_env()`, observation validation,
  sampled/invalid `MultiDiscrete` actions, reset/termination/truncation behavior,
  seed forwarding, mapper validation, and separation of the observation from
  simulator `info`.
- [ ] **Not yet an operational smart-home environment.** The default
  observation is a one-element `float32` vector; the default action space is
  the approved internal `action-space-v1` `MultiDiscrete`; the default action
  translator is identity; and no authoritative simulator implementation is
  connected. The mock, `ObservationMapper`, and action decoder still require
  explicit injection for development integration.

## 0. Contract alignment — prerequisite

- [ ] **Approve shared state and observation inputs.** Backend and
  Simulator/environment owners: agree the versioned `house-state-v1` fields,
  canonical room IDs, units, types, optionality, timestamp/time-step fields,
  and whether electricity price is policy-visible.
- [ ] **Confirm and deliver the simulator boundary.** MVP §2 now specifies
  `reset(seed, options) -> (HouseStateV1, reset_info)` and
  `step(validated_commands) -> (next_state, reward, terminated, truncated,
  step_info)`. Simulator/environment and Backend must confirm the maintained
  implementation, concrete command/info types, scenario options, cadence,
  terminal conditions, horizon ownership, and failure/rollback semantics.
- [x] **Set Simulator and RL training cadence.** One environment step advances
  60 minutes and the RL training episode horizon is 168 steps. The Simulator
  remains configurable for other callers; Backend demo/evaluation cadence is
  still an external integration decision.
- [x] **Approve internal policy action encoding.** MVP §4 approves
  `action-space-v1`: `MultiDiscrete([2, 4, 25, 2, 4, 25])`, explicit light/HVAC
  mappings, and 16–28 °C setpoints in 0.5 °C increments.
- [ ] **Finalize public command behavior.** Backend and Simulator/environment:
  confirm public room IDs and target validation/requiredness, off-mode target
  serialization, complete-state/changed-only and no-op semantics, and
  duplicate/conflict/idempotency behavior.
- [ ] **Implement occupancy profiles and finalize policy visibility.**
  Simulator/environment and Backend: implement the approved room-occupancy
  and wake/sleep schedules in versioned profiles. Define profile assignment,
  any seeded variation, and whether activity/planned occupancy is excluded
  from policy inputs.
- [ ] **Approve comfort and safety criteria.** Project decision-makers and
  Simulator/environment: specify applicable comfort bands and absolute safety
  limits; the simulator implements and enforces physical safety constraints.
- [ ] **Approve reward criteria.** Project decision-makers, informed by
  Simulator/environment: define component calculations, invalid-action
  treatment, and reward version. MVP assigns the scalar reward to the
  simulator; approved scales/weights do not define component calculations.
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
- [x] Make the default Gymnasium action space config-backed
  `action-space-v1` `MultiDiscrete([2, 4, 25, 2, 4, 25])`; retain explicit
  overrides for tests and alternative configurations.
- [x] Load and validate environment settings from
  [`configs/smart_home.yaml`](./configs/smart_home.yaml).
- [x] Test the Gymnasium API using a deterministic fake simulator.
- [ ] Replace placeholder observation dimensions and bounds only after their
  contracts are approved; confirm the public validator/simulator accepts the
  approved internal action grid before training.
- [ ] Re-run API and lifecycle validation against the authoritative simulator
  once its interface and implementation are available.

## 2. Observation mapper — implemented; simulator validation pending

- [x] Agree the mapper's module location and ownership. The mapper is owned by
  the RL Agent/training team at
  [`rl_agent/env/observation_mapper.py`](./rl_agent/env/observation_mapper.py). It converts
  the authoritative simulator state into the approved numerical policy
  observation. `SmartHomeEnv` calls it but does not contain mapping logic.
- [x] Define a versioned RL numeric observation schema and deterministic
  feature ordering from the selected current-state fields in
  [`rl_agent/schemas/observation-v1.md`](./rl_agent/schemas/observation-v1.md).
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
  [`rl_agent/decode/action_decoder.py`](./rl_agent/decode/action_decoder.py).
- [x] Ensure decoded commands control lighting/HVAC only; preserve the raw
  action; reject invalid actions explicitly; do not silently clamp or coerce.
- [ ] During initial development training, fail the attempt explicitly for an
  invalid PPO action or failed decode/validation; verify the simulator does not
  step and the raw action/error are recorded.
- [x] Produce the complete internal requested state and only changed-control
  command proposal; no-op actions yield no commands. This does not approve the
  public `policy-decision-v1` update convention.
- [ ] Confirm and test public target requirements/serialization and the
  approved duplicate/conflicting-command policy.

**Blocked by:** public command schema/semantics and Backend/Simulator
confirmation that public validation accepts `action-space-v1` outputs.

## 4. Reward implementation — pending reward approval

- [x] Provide a standalone, testable reward aggregate that applies only the
  MVP-approved weights, scales, four component slots, and no-clipping rule.
- [x] Implement the proposed `reward-v1` raw component calculations for
  time-weighted discomfort, lighting mismatch, authoritative variable cost,
  and HVAC running-to-running start counting. These rules are pending team
  approval and are not authoritative simulator measurements.
- [ ] Approve the raw component formulas and reward version, and obtain
  authoritative simulator measurements for them.
- [ ] Connect the standalone aggregate to `SmartHomeEnv`; do not integrate it
  until authoritative reward inputs and a reward version are approved.
- [x] Add a fail-fast `SmartHomeEnv` reward callback adapter. The existing mock
  cannot provide reward-v1 interval measurements, so no raw reward component
  is claimed as integrated; the adapter raises instead of fabricating values.
- [ ] Provide an authoritative simulator-specific input builder after the
  Simulator/environment team confirms event schema, timestamps, HVAC unit IDs,
  and measurement availability.
- [ ] Keep training reward distinct from simulator state and evaluation
  metrics; do not train on unapproved comfort, energy, or safety assumptions.
- [ ] Test component calculations, units, edge cases, and any approved
  invalid-action treatment.

**Blocked by:** team approval of proposed comfort/safety, lighting, cost,
equipment-start, and timing rules; authoritative simulator measurements;
and reward version. The standalone module requires explicit interval data and
intentionally supplies no mock/API defaults.

## 5. Authoritative simulator integration and environment validation

- [x] Provide a deterministic, explicitly provisional mock simulator at
  [`rl_agent/env/mock_simulator.py`](./rl_agent/env/mock_simulator.py) for local
  Gymnasium and observation-mapper development. Its interface and assumptions
  are not authoritative and do not satisfy simulator integration.
- [ ] Obtain the shared simulator implementation/package and its maintained,
  versioned interface conforming to MVP §2. The current
  `AuthoritativeSimulator` protocol is only an initial connection point, not
  confirmation of the final contract.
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
implementation and Backend/Simulator confirmation of concrete reset/step
types, cadence, termination/truncation, and failure semantics.

## 6. PPO training — do not start with the current placeholders

- [x] Provide PPO 2.9.2 configuration loading and validation for the approved
  `action-space-v1` dimensions.
- [x] Provide checkpoint callbacks and save/load interfaces for PPO models.
- [x] Provide an episode metrics callback and MLflow run/artifact scaffolding.
- [x] Preserve a hard training gate that refuses PPO runs until observation,
  reward, simulator, public-command, episode, and explicit training approvals
  are all enabled.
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

**Do not begin PPO training with the default placeholder observation, mock
simulator, or provisional reward path.** Internal action-space-v1 is approved,
but training still requires approved observations, a public command contract
accepted by the authoritative simulator, authoritative simulator/reward
integration, and a reproducible episode protocol.
Formal baseline/evaluation claims additionally require the approved evaluation
protocol.
