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

Read `architecture.md` before implementing or modifying project modules.

Follow the existing folder hierarchy and the responsibilities defined for each module.

Do not introduce alternative architectures or move existing modules without discussing the reason first.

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
- Do not expose evaluation-only information to the policy.
- Keep safety enforcement inside the environment so training and deployment use consistent constraints.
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

1. Inspect the existing project structure.
2. Read `architecture.md` and this document.
3. Identify the modules affected.
4. Explain the proposed implementation briefly.
5. Identify potential compatibility issues.

After implementation:

1. Explain what changed.
2. List modified and created files.
3. Report tests executed and their results.
4. Identify remaining limitations or open decisions.

If a requirement is ambiguous or conflicts with the existing architecture, ask before making assumptions.

**Fundamental rule: Preserve working functionality and maintain architectural consistency.**