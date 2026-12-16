# RL Agent – Project Development Instructions

## 1. Project Overview

This project develops a Reinforcement Learning (RL) agent for SmartHome RL, an intelligent home energy management application.

The agent uses Proximal Policy Optimization (PPO) to control lighting and HVAC systems in a two-room home:

- Living room
- Bedroom

**Primary objective:** Maintain user comfort while minimizing electricity consumption and cost.

**Priority:** User comfort takes precedence over energy savings.

The complete application includes a backend and frontend. This repository focuses on developing the RL agent and its supporting components.

## 2. Project Scope and Responsibilities

The RL Agent is responsible for:

- Smart-home RL environment integration.
- Observation and action processing.
- Reward function implementation.
- PPO model training.
- Training experiment tracking.
- Model evaluation and baseline comparison.
- Model checkpointing and release.
- Providing an inference interface for backend integration.

The agent must remain independent of frontend implementation and application-specific API logic.

Other backend components are responsible for receiving application requests, maintaining application state, validating and executing commands, and communicating with the frontend.

## 3. Technology Stack

Use runtime dependencies defined in `requirements.txt` and development/test
dependencies defined in `requirements-dev.txt`. Keep the dependency lists
curated; do not copy the full lockfile into either direct requirements file.

Main technologies:

- Python
- PyTorch
- Gymnasium
- Stable-Baselines3 (PPO)
- sb3-contrib (MaskablePPO, if required)
- NumPy
- Pandas
- Pydantic
- PyYAML
- MLflow
- Matplotlib

Pytest is a development dependency declared in `requirements-dev.txt`.
Astral is optional and should be added to the runtime requirements only if the
environment uses calculated sunrise/sunset data. PyTorch and Matplotlib may be
installed transitively by Stable-Baselines3.

Do not introduce additional dependencies without explaining why they are
necessary.

## 4. Architecture and Project Structure

Read the repository-root `MVP_REQUIREMENTS.md` first. It is the authoritative
source for MVP scope, shared contracts, component ownership, and acceptance
criteria. Treat its **OPEN** items as undecided; do not resolve them by relying
on this document, older drafts, or current implementation behavior.

Read `architecture.md` before implementing or modifying project modules.

Follow the existing folder hierarchy and the responsibilities defined for each module.

Do not introduce alternative architectures or move existing modules without discussing the reason first.

### Simulator and observation boundary

- Use the authoritative simulator defined by `MVP_REQUIREMENTS.md` for both
  training and evaluation. Do not reimplement its state-transition dynamics
  inside the RL Agent.
- Implement a Gymnasium adapter that translates simulator states and actions
  to the interfaces required by the RL algorithm.
- Use `house-state-v1` as the authoritative application-state input. Map it to
  the numerical observation consumed by PPO; version this internal schema
  separately, for example as `rl-observation-v1`.
- Implement the mapping in `rl_agent/env/observation_mapper.py`, owned by the RL
  Agent/training team. `SmartHomeEnv` calls the mapper and does not contain
  the mapping logic.
- The observation mapper may include only fields explicitly available or
  permitted by `MVP_REQUIREMENTS.md`.

### Occupancy profiles and randomness

- Use only the fixed occupancy profiles approved in `MVP_REQUIREMENTS.md`.
  Do not import profiles from another prototype or invent occupancy behavior.
- If the MVP permits selecting among profiles or variation within them, use
  only that permitted variation and seed its randomness so episodes are
  reproducible.
- If the required profiles or permitted variation remain **OPEN**, do not
  assume a profile definition; record the dependency and wait for approval
  before using it for training.

### Action and command boundary

- Treat the command semantics in section 4 of `MVP_REQUIREMENTS.md` as the
  source of truth. RL Agent code and documentation must not define a competing
  public command format or reinterpret simulator behavior.
- Once the PPO action-space decisions are confirmed, implement a deterministic
  action encoder/decoder between that versioned internal action and the MVP
  `policy-decision-v1` shape. Decoding must produce the complete
  `requestedState` and only the commands that change the current state; an
  empty `commands` list means no changes.
- Preserve the raw PPO action with its decision for traceability. Validate
  conversions explicitly; do not silently clamp, coerce, or substitute
  invalid actions or commands.
- Do not finalize, train against, or release a PPO action space until the
  relevant decisions in `MVP_REQUIREMENTS.md` are confirmed, including action
  encoding, setpoint range and increment, command-update semantics, and
  duplicate/conflicting-command handling.

Maintain clear separation between:

- Environment and simulation logic.
- Agent inference and action decoding.
- Training and evaluation.
- Configuration and schemas.
- Model artifacts and experiment reports.

## 5. Development Rules

1. Implement one development phase at a time.
2. Do not implement future phases unless explicitly requested.
3. Write tests for every new module.
4. Run relevant tests before considering a phase complete.
5. Do not modify working functionality unnecessarily.
6. Do not duplicate existing responsibilities across modules.
7. Use type hints and meaningful names.
8. Validate external inputs and configurations.
9. Handle errors explicitly; do not silently ignore invalid data or commands.
10. Keep implementation modular and extensible.
11. Update relevant documentation when changing architecture, schemas,
    configuration, or integration behavior.
12. Run the tests from the `Backend/RL_Agent` directory with the project
    interpreter: `..\..\.venv\Scripts\python.exe -m pytest`.

## 6. Reinforcement Learning Requirements

- Use Gymnasium-compatible environment interfaces.
- Start with PPO using Stable-Baselines3.
- Consider MaskablePPO only when action masking is necessary.
- Keep observations, actions, and reward definitions consistent with their versioned schemas.
- Use the MVP command semantics as the public command source of truth; do not
  finalize the internal PPO action schema while its required decisions remain
  open.
- Do not expose evaluation-only information to the policy.
- Use the authoritative simulator's safety enforcement so training and evaluation share the same constraints; do not duplicate or redefine those constraints in the Gymnasium adapter.
- Use deterministic inference for evaluation.
- Preserve normalization statistics with the corresponding model checkpoints.

Never change observation, action, command, or reward schemas without updating their version and associated tests.

## 7. Reproducibility and Experiment Tracking

Training and evaluation results are important project deliverables.

Every experiment must preserve, where applicable:

- Configuration and hyperparameters.
- Random seeds.
- Git commit.
- Dependency versions.
- Reward version and weights.
- Training metrics and logs.
- Checkpoints and model artifacts.
- Evaluation results.
- Run status and failure details.

Use MLflow for experiment tracking.

Do not overwrite previous experiment results or checkpoints.

## 8. Physics and Reward Function Rules

The environment must represent the two rooms, lighting, HVAC behavior, temperature dynamics, occupancy, daylight, and electricity tariffs.

Comfort must have priority over electricity cost.

Implement the reward function only from team-approved criteria and weights.
Use descriptive variable names in code for each component and its weight, such
as `discomfort_penalty`, `energy_cost`, `lighting_penalty`,
`equipment_switching_penalty`, `discomfort_weight`, and `energy_cost_weight`.
Do not use abbreviated formula symbols such as `C_t`, `E_t`, or `w_c` as code
variable names. Keep each component separately inspectable in training
diagnostics, and record the reward version with each run.

Before changing thermal behavior, safety rules, or reward calculations:

- Explain the proposed change.
- Explain its expected impact.
- Update relevant configuration and documentation.
- Add or update tests.

If training results are unexpected, investigate the environment, observations, action decoding, and reward function before changing PPO hyperparameters.

## 9. Git and Phase Management

For branch and pull-request instructions, use the repository's
[`CONTRIBUTION_GUIDE.md`](../../docs/CONTRIBUTION_GUIDE.md); they are
intentionally not duplicated here. Keep RL work limited to one authorized
phase at a time.

Each development phase must have:

- A clearly defined objective.
- Implementation limited to that objective.
- Relevant tests.
- A summary of modified files.
- A summary of test results.
- A suggested Git commit message.

Do not commit, push, or merge changes without explicit authorization.

## 10. AI Development Workflow

Before implementing a task:

1. Read the repository-root `MVP_REQUIREMENTS.md` and identify applicable
   requirements and unresolved decisions.
2. Inspect the existing project structure.
3. Read `architecture.md` and this document.
4. Identify the modules affected.
5. Explain the proposed implementation briefly.
6. Identify potential compatibility issues.

After implementation:

1. Explain what changed.
2. List modified and created files.
3. Report tests executed and their results.
4. Identify remaining limitations or open decisions.

If a requirement is ambiguous or conflicts with the existing architecture, ask before making assumptions.

**Fundamental rule: Preserve working functionality and maintain architectural consistency.**