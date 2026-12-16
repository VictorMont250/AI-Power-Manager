# AI Power Manager: Smart Home RL Agent

AI Power Manager is a team project exploring reinforcement learning for
household energy management. The system models a two-room home and trains a
Proximal Policy Optimization (PPO) agent to control lighting and HVAC while
prioritizing occupant comfort and reducing energy use and cost.

This repository contains the simulator, RL training and inference code,
evaluation tools, API services, and a web frontend. The authoritative scope,
contracts, ownership boundaries, and acceptance criteria are in
[MVP_REQUIREMENTS.md](MVP_REQUIREMENTS.md).

## Project goals and boundaries

- Simulate a home with a living room and bedroom, occupancy, indoor and
  outdoor temperatures, lighting, HVAC, and electricity tariffs.
- Let the policy request lighting and HVAC controls; it cannot directly set
  temperature, occupancy, energy use, or other physical outcomes.
- Keep state transitions, safety enforcement, energy measurements, and scalar
  reward owned by the simulator.
- Evaluate frozen policies under recorded, reproducible conditions and report
  comfort alongside energy and cost.
- Provide backend data and policy-demo APIs, with a frontend for playback,
  run browsing, and visualization.

The simulator advances in hourly intervals. The current training environment
uses 168-step episodes. The simulator enforces a 15 °C minimum indoor
temperature; this is a safety limit, not a comfort target or a success
threshold.

## System overview

```text
                         +----------------------+
                         | Next.js web frontend |
                         | demo, policies, runs |
                         +----------+-----------+
                                    | HTTP
                                    v
+----------------+     +------------+-----------+     +-------------------+
| PPO training   | --> | Backend API / runner   | --> | Smart-home        |
| and evaluation |     | policy, run, demo APIs |     | simulator         |
+-------+--------+     +--------------------------+     +---------+---------+
        |                           |                            |
        +-------- MLflow runs ------+----------------------------+
                                    |
                                    v
                         recorded metrics and traces
```

For evaluation and policy demos, the backend invokes the policy, validates
its proposed controls, advances the simulator, and returns the resulting
state and measurements. The frontend displays those results; it does not
implement the house physics or choose policy actions.

## Repository map

| Path | Responsibility |
|---|---|
| [`Backend/simulator/`](Backend/simulator/) | Reusable Python simulator: state, schedules, thermal dynamics, energy measurements, and reward. |
| [`Backend/RL_Agent/`](Backend/RL_Agent/) | Gymnasium environment adapter, observation mapper, PPO action decoder, training pipeline, policy registry, and MLflow integration. |
| [`evaluation/`](evaluation/) | Frozen-policy evaluation runner, trajectory recording, scorecard computation, run manifest, and evaluation tests. |
| [`Backend/API/api.py`](Backend/API/api.py) | Legacy energy-data API and dashboard, including weather, tariff, energy estimates, and the separate Random Forest energy-prediction feature. |
| [`Backend/API/mvp_api.py`](Backend/API/mvp_api.py) | MVP endpoints for seeded demos, policy demos, run/trajectory retrieval, and health checks. |
| [`house_frontend/`](house_frontend/) | Next.js interface for the simulator, policy selection, run history, training metrics, evaluation results, and 3D playback. |
| [`MVP_REQUIREMENTS.md`](MVP_REQUIREMENTS.md) | Authoritative MVP requirements and open decisions. |

The Random Forest energy predictor in the legacy API is a separate feature; it
is not the PPO control policy.

## Shared contracts and policy

The project uses versioned interfaces at the simulator, RL, and API
boundaries:

- `house-state-v1` represents the simulator's current application state.
- `observation-v1` maps approved current-state fields into the 23-feature
  numeric observation used by the RL code.
- `action-space-v1` is a six-component Gymnasium `MultiDiscrete` action:
  light, HVAC mode, and setpoint for each room. Setpoints range from 16 °C to
  28 °C in 0.5 °C increments.
- `reward-v1` is calculated by the simulator. The agent consumes its scalar
  reward; evaluation metrics are recorded separately.

The MVP requirements are the source of truth when an older prototype or
component document differs. Some cross-team details of the public state and
command contracts, profile ownership, and final evaluation protocol remain
open. Do not treat example values or prototype behavior as approved where the
requirements mark them open.

## Current implementation status

The repository includes a simulator package, PPO training and inference
components, evaluation tooling, API routes, and a frontend. Their existence
does not by itself mean the MVP acceptance criteria have been met. See the
[RL implementation checklist](Backend/RL_Agent/IMPLEMENTATION_CHECKLIST.md)
and [MVP requirements](MVP_REQUIREMENTS.md) for cross-component dependencies
and remaining decisions.

The current
[`ppo_training.yaml`](Backend/RL_Agent/configs/ppo_training.yaml) configures
PPO with five parallel environments, a 1,000,000-timestep budget, seed 42,
and checkpoints every 20,000 timesteps. These are training settings, not
evidence of a completed run or of policy performance. Review the saved
MLflow run and its evaluation results before making performance claims.

The frontend supports mock mode when `BACKEND_URL` is unset and backend mode
when it is set. Playback currently uses paged HTTP requests; it is not a
persistent WebSocket or server-sent-events session. The backend policy demo
replays a selected policy through the simulator and reports unavailable
checkpoints explicitly.

## Getting started

### 1. Install Python dependencies

Python 3.11 or newer is required for the RL Agent. From the repository root:

```bash
python3 -m venv .venv
cd Backend/RL_Agent
../../.venv/bin/python -m pip install -r requirements-dev.txt
cd ../..
```

The RL Agent requirements install the RL package and the shared simulator in
editable mode.

### 2. Start the MVP backend

In a terminal, from the repository root:

```bash
cd Backend/API
PYTHONPATH=../.. ../../.venv/bin/python mvp_api.py
```

The MVP API listens on port `8138` by default. Set `MVP_API_PORT` to use a
different port. Its health endpoint is `http://localhost:8138/health`.

### 3. Start the frontend

In another terminal:

```bash
cd house_frontend
pnpm install
BACKEND_URL=http://localhost:8138 pnpm dev
```

Open the local URL printed by Next.js. If `BACKEND_URL` is omitted, the
frontend uses its mock data instead of the backend. See the
[frontend guide](house_frontend/FRONTEND.md) for data flow and UI details.

### Optional: run the legacy energy API

The legacy data API is separate from the MVP policy-demo service. From
`Backend/API`:

```bash
../../.venv/bin/python api.py
```

It listens on port `8137` by default. Its weather features may require
internet access. For its full endpoint list and data notes, see the
[API README](Backend/API/README.md).

## Training, evaluation, and tests

### Train PPO

The checked-in VS Code task runs the training configuration and names the
current run `ppo-training-004`. The equivalent command, from
`Backend/RL_Agent`, is:

```bash
../../.venv/bin/python -m rl_agent.train.cli \
  --config configs/ppo_training.yaml \
  --env-factory rl_agent.train.offline_environment:create_environment \
  --final-model reports/ppo_training_004.zip \
  --run-name ppo-training-004
```

The CLI validates configured training approvals, logs the run to MLflow, saves
the requested model, and writes configured checkpoints. Use a new run name and
model path for each training attempt; do not overwrite previous releases.
See the [backend integration guide](Backend/RL_Agent/README_BACKEND_INTEGRATION.md)
for MLflow and model-validation steps.

### Evaluate policies

The evaluation runner evaluates the rule-based baseline and each available
registered PPO release in the `working_weekday` scenario, then records
trajectories and scorecards in MLflow. Unavailable PPO checkpoints are skipped
with a message. From the repository root, with the Python dependencies
installed:

```bash
PYTHONPATH=Backend/RL_Agent:. .venv/bin/python -m evaluation.runner
```

Evaluation scenarios, required run data, and scorecard definitions are in
[`evaluation/`](evaluation/). Final comparisons should use matched conditions
and the approved evaluation protocol.

### Run tests

From the repository root:

```bash
# RL Agent
cd Backend/RL_Agent
../../.venv/bin/python -m pytest
cd ../..

# Simulator and evaluation
PYTHONPATH=Backend/RL_Agent:. .venv/bin/python -m pytest \
  Backend/simulator/tests evaluation

# MVP API
cd Backend/API
PYTHONPATH=../RL_Agent:../.. ../../.venv/bin/python -m unittest test_mvp_api
cd ../..

# Frontend
cd house_frontend
pnpm lint
pnpm build
```

## Project documentation

- [Final project report and verified status snapshot](docs/FINAL_PROJECT_REPORT.md)
- [MVP requirements and acceptance criteria](MVP_REQUIREMENTS.md)
- [RL Agent architecture](Backend/RL_Agent/architecture.md)
- [RL implementation checklist](Backend/RL_Agent/IMPLEMENTATION_CHECKLIST.md)
- [RL/backend integration guide](Backend/RL_Agent/README_BACKEND_INTEGRATION.md)
- [Data and policy-demo API guide](Backend/API/README.md)
- [Backend responsibilities and service overview](Backend/API/BACKEND.md)
- [Frontend guide](house_frontend/FRONTEND.md)
- [Evaluation guide](evaluation/README.md)
- [Contribution guide](docs/CONTRIBUTION_GUIDE.md)
