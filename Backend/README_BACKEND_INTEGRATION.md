# RL Agent – Backend Integration Guide

## 1. Overview

The RL Agent provides a trained PPO (Proximal Policy Optimization) model that recommends smart-home control actions.

It supports two rooms:
- Living room
- Bedroom

It controls:
- Lighting (ON/OFF)
- HVAC mode (OFF, HEAT, COOL, AUTO)
- HVAC temperature targets (16–28°C, in 0.5°C increments)

The RL Agent generates recommendations. It does not execute commands or own the authoritative house state.

### Responsibilities

| Component | Responsibility |
|---|---|
| RL Agent | Load trained model, process observations, predict actions, decode commands |
| Backend | Provide current house state, validate and execute commands, coordinate application workflow |
| Simulator | Apply transitions, maintain authoritative state, calculate reward |
| Frontend | Communicate with Backend through its API |

## 2. Architecture and inference flow

The expected integration flow is:

1. Backend obtains the current authoritative `house-state-v1`.
2. Backend passes the state to the RL Agent.
3. RL Agent maps the state into the model observation.
4. PPO predicts an action.
5. Action decoder translates the prediction into `agent-command-v1`.
6. Backend validates and executes the commands.
7. Backend retrieves and distributes the updated house state.

The Backend should load the model once during application initialization, not on every request.

The evaluation demo is integrated at
`GET /api/mvp/policy-demo/policies`,
`GET /api/mvp/policy-demo/scenarios`, and
`POST /api/mvp/policy-demo/run`. It uses the shared evaluation policy registry
and authoritative simulator. The frontend selects an available policy and
scenario, creates a stateless playback session, and requests trajectory pages.
The PPO checkpoint is loaded once per backend process; an unavailable model is
reported rather than silently replaced by the baseline.

## 3. Backend integration interface

### Main public class

Current implementation:

`rl_agent/interface/agent.py`

Public export:

`rl_agent/interface/__init__.py`

Current import:

```python
from rl_agent.interface import SmartHomeAgent
```

### Required constructor

```python
agent = SmartHomeAgent(
    model_path="reports/ppo_training_004.zip",
    observation_mapper=observation_mapper,
)
```

The constructor:
- Checks that the model file exists.
- Loads the PPO model.
- Stores the observation mapper.

### Prediction method

```python
result = agent.predict(
    house_state,
    deterministic=True,
)
```

Input:
- `house_state`: authoritative `house-state-v1` mapping.
- `deterministic`: optional boolean, defaults to `True`.

Output:

```python
{
    "schemaVersion": "agent-command-v1",
    "rawAction": [1, 0, 24, 0, 0, 1],
    "requestedState": {
        "living": {
            "lightOn": True,
            "hvacMode": "off"
        },
        "bedroom": {
            "lightOn": False,
            "hvacMode": "off"
        }
    },
    "commands": [
        {
            "type": "set_light",
            "room": "living",
            "on": True
        }
    ]
}
```

The values above are an example of a real inference result, not fixed output.

### Important implementation files

| File | Responsibility |
|---|---|
| `rl_agent/interface/agent.py` | Public inference class and prediction |
| `rl_agent/interface/__init__.py` | Public class export |
| `rl_agent/env/observation_mapper.py` | Converts house state into model observations |
| `rl_agent/decode/action_decoder.py` | Converts raw PPO actions into requested state and commands |
| `rl_agent/train/offline_environment.py` | Creates the development/training simulator environment |
| `reports/ppo_training.zip` | PPO Training 001 artifact |
| `reports/ppo_training_002.zip` | PPO Training 002 artifact |
| `reports/ppo_training_003.zip` | PPO Training 003 artifact |
| `reports/ppo_training_004.zip` | PPO Training 004 artifact; current registry default |

### Package namespace

The RL Agent uses the unique `rl_agent` package namespace to avoid conflicts
with generic packages named `src` when imported into the backend process.
Install it in the shared environment with `pip install -e .` from
`Backend/RL_Agent`; its runtime dependencies remain listed in
`requirements.txt`.

## 4. Input and observation requirements

The agent expects the authoritative `house-state-v1` structure.

The observation mapper extracts 23 features, including:

- Local hour (sine and cosine representation)
- Household occupancy
- Outdoor temperature
- Electricity price
- Room occupancy
- Indoor temperature
- Lighting state
- HVAC mode
- HVAC target temperature
- HVAC running state

### Normalization

The current offline environment uses identity normalization:

```python
normalization_means = {
    name: 0.0 for name in CONTINUOUS_FEATURES
}

normalization_stds = {
    name: 1.0 for name in CONTINUOUS_FEATURES
}
```

The Backend must use the same normalization values as the model was trained with.

Do not introduce different normalization values without retraining or explicitly validating compatibility.

## 5. Action and command interpretation

The PPO action contains six values:

```text
[living_light, living_hvac_mode, living_setpoint,
 bedroom_light, bedroom_hvac_mode, bedroom_setpoint]
```

| Value | Meaning |
|---|---|
| Light 0 | OFF |
| Light 1 | ON |
| HVAC 0 | OFF |
| HVAC 1 | HEAT |
| HVAC 2 | COOL |
| HVAC 3 | AUTO |
| Setpoint index 0–24 | 16–28°C in 0.5°C increments |

When HVAC mode is OFF, the decoder omits `targetC` from the requested state and command. The raw setpoint index is ignored.

The decoder compares the requested state with the current house state and generates commands only for changes.

**Backend responsibilities:**
- Validate commands against the approved public command contract.
- Execute commands through the appropriate simulator/backend interface.
- Handle execution errors.
- Retrieve and distribute the updated authoritative state.

The RL Agent does not execute commands itself.

## 6. Integration tests

The following three tests have passed.

Run them from the `Backend/RL_Agent` directory.

### Test 1 – Trained agent inference

**File:**

`tests/test_agent_inference.py`

**Command:**

```powershell
..\..\.venv\Scripts\python.exe -m pytest tests/test_agent_inference.py -v -s
```

**Input:**
- Original trained model: `reports/ppo_training.zip` (single environment)
- A valid `house-state-v1` state from the development simulator.
- Observation mapper using the training normalization.

**Expected output:**
- PPO model loads.
- Observation is generated.
- PPO predicts a six-component action.
- Action decoder produces `agent-command-v1`.

Example result:

```python
Raw action: [1, 0, 24, 0, 0, 1]

Requested state: {
    "living": {
        "lightOn": True,
        "hvacMode": "off"
    },
    "bedroom": {
        "lightOn": False,
        "hvacMode": "off"
    }
}

Commands: [
    {"type": "set_light", "room": "living", "on": True}
]
```

This test validates model loading, observation mapping, prediction, and action decoding.

### Test 2 – Agent commands applied to simulator

**File:**

`tests/test_agent_simulator_integration.py`

**Command:**

```powershell
..\..\.venv\Scripts\python.exe -m pytest tests/test_agent_simulator_integration.py -v -s
```

**Input:**
- Trained PPO model.
- Current simulator house state.
- Commands generated by the agent.

**Expected output:**
- Simulator accepts the agent's commands.
- Simulator completes a transition.
- Returned state reflects the requested light and HVAC settings.
- Simulator returns its authoritative scalar reward.

The successful test confirmed:
- Living-room light became ON.
- Bedroom light remained OFF.
- Both HVAC systems remained OFF.
- A scalar reward was returned.

This test validates the agent-to-simulator command integration for the observed lighting action.

### Test 3 – HVAC activation and temperature target

**File:**

`tests/test_agent_hvac_integration.py`

**Command:**

```powershell
..\..\.venv\Scripts\python.exe -m pytest tests/test_agent_hvac_integration.py -v -s
```

**Input:**

A manually specified simulator command:

```python
commands = [
    {
        "type": "set_hvac",
        "room": "living",
        "mode": "heat",
        "targetC": 22.0,
    }
]
```

**Expected output:**

```python
Living-room HVAC: {
    "mode": "heat",
    "targetC": 22.0,
    "running": True
}
```

The bedroom HVAC remains OFF.

This test validates the simulator's HVAC command handling and temperature-target application. It does not test whether PPO independently selects this HVAC action.

## 7. Training commands

The offline simulator cadence and episode horizon are configured in
`configs/training_environment.yaml`: one step is 60 minutes and each episode
is 168 steps (one simulated week). The PPO budget remains `total_timesteps`
in the selected PPO YAML; it is independent of episode length. Training and
smoke training use the same environment configuration. Demo/evaluation
callers retain their own simulator cadence and episode settings.

The PPO `gamma` values remain `0.99`. Because gamma is applied once per
decision, preserving the prior 15-minute discount rate under hourly decisions
would suggest approximately `0.9606` (`0.99 ** 4`). Reassess this choice when
validating hourly training; it was not changed as part of this implementation.

All commands below use the repository-level virtual environment:

`Backend/.venv` (repository-relative path: `.venv`).

Run them from the repository root in PowerShell.

### Install dependencies

From the RL Agent directory:

```powershell
Push-Location .\Backend\RL_Agent

..\..\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

Pop-Location
```

This installs the RL Agent development dependencies and the simulator package required by the training environment.

### Mock / smoke training

```powershell
Push-Location .\Backend\RL_Agent

..\..\.venv\Scripts\python.exe -m rl_agent.train.cli --config configs/ppo_smoke.yaml --env-factory rl_agent.train.offline_environment:create_environment --final-model reports/ppo_smoke.zip --run-name ppo-smoke-001

Pop-Location
```

Purpose:
- Verify the training pipeline.
- Validate environment creation.
- Verify PPO training execution.
- Verify model saving.
- Verify MLflow tracking.

This is a short validation run, not the final model training.

Expected model:

`Backend/RL_Agent/reports/ppo_smoke.zip`

### Full PPO training

```powershell
Push-Location .\Backend\RL_Agent

..\..\.venv\Scripts\python.exe -m rl_agent.train.cli --config configs/ppo_training.yaml --env-factory rl_agent.train.offline_environment:create_environment --final-model reports/ppo_training_004.zip --run-name ppo-training-004

Pop-Location
```

Purpose:
- Execute the configured full training run.
- Record training information in MLflow.
- Save the final trained PPO model.
- Save configured checkpoints.

Expected model:

`Backend/RL_Agent/reports/ppo_training_004.zip`

The current `configs/ppo_training.yaml` sets a 1,000,000-timestep budget,
five parallel environments, seed 42, and a 20,000-timestep checkpoint
frequency. These are configuration values, not evidence that a run completed
or that the policy meets evaluation goals.

Configuration values, including the training timestep count and approval gates, are controlled by the corresponding YAML file.
The CLI applies `ppo.n_envs` when creating the vectorized training environment
and logs it as the `ppo.n_envs` MLflow parameter. The frontend displays that
parameter with the other settings for newly logged runs; existing MLflow runs
are not retroactively changed.

The `public_command_contract_approved` setting concerns the public Backend command contract. It is separate from the offline simulator training workflow.

## 8. MLflow service

MLflow is used to inspect and compare training runs.

The current tracking database is:

`Backend/RL_Agent/reports/mlflow.db`

### Launch MLflow UI

From the repository root:

```powershell
Push-Location .\Backend\RL_Agent

..\..\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///./reports/mlflow.db --port 5000
```

Open:

http://localhost:5000

Keep the PowerShell terminal running while using the UI.

To stop the service:
- Return to the terminal.
- Press `Ctrl+C`.
- Run `Pop-Location` if the PowerShell location has not already been restored.

### What to inspect in MLflow

Select the relevant experiment and training run.

Inspect:
- Parameters: PPO configuration and training settings.
- Metrics: recorded training and episode metrics.
- Artifacts: saved files uploaded to the MLflow run.
- Runs: compare smoke and full training executions.

Note: A model or checkpoint saved locally is not automatically an MLflow artifact. Check the implementation and run artifacts to confirm what was actually uploaded.

The MLflow UI is a development and monitoring tool. The Backend does not need to run MLflow to perform inference.

## 9. Model validation

The trained model can be checked independently.

From `Backend/RL_Agent`:

```powershell
..\..\.venv\Scripts\python.exe -m zipfile -t reports/ppo_training_004.zip
```

Then verify that Stable-Baselines3 can load it:

```powershell
..\..\.venv\Scripts\python.exe -c "from stable_baselines3 import PPO; model = PPO.load('reports/ppo_training_004.zip'); print('Model loaded successfully'); print('Observation space:', model.observation_space); print('Action space:', model.action_space)"
```

Expected:
- Model archive passes ZIP validation.
- PPO model loads successfully.
- Observation and action spaces are displayed.

## 10. Integration status and limitations

The integration has been exercised with the real checkpoint and baseline:
- Both policies completed 168-step evaluations through the policy-demo API.
- Both produced lighting and HVAC commands; every recorded step passed
  simulator validation.
- The frontend policy/scenario catalogs, session creation, and paged PPO
  trajectory were verified through the frontend-to-backend route chain.
- The frontend production build and targeted Python tests passed.

Production deployment, load testing, and concurrent-request behavior have not
been validated. Evaluation quality still needs to be assessed against the
project's approved performance criteria; successful execution alone is not a
claim that PPO outperforms the baseline.

## 11. Backend integration checklist

- [x] Agree on the final Python package namespace and import strategy (`rl_agent`).
- [x] Make the RL Agent package and its dependencies available to Backend.
- [x] Confirm the `house-state-v1` input contract.
- [x] Confirm observation feature order and normalization.
- [x] Load the trained PPO model once during Backend initialization.
- [x] Call `SmartHomeAgent.predict()` using the current house state.
- [x] Validate the returned action through the simulator environment.
- [x] Execute commands through Backend-owned orchestration and the simulator.
- [x] Retrieve and return the updated authoritative house state.
- [x] Handle invalid policies, unavailable models, and inference errors.
- [x] Test lighting and HVAC through the complete Backend policy-demo path.

## 12. Evaluation Team – Validation Checklist

The Evaluation team is responsible for validating the trained agent's decision-making performance using the authoritative Smart Home Simulator.

### A. Model and integration readiness

- [ ] Confirm the trained PPO model loads successfully.
- [ ] Confirm the observation space matches the expected 23 features.
- [ ] Confirm the action space matches `MultiDiscrete([2, 4, 25, 2, 4, 25])`.
- [ ] Confirm the agent receives valid `house-state-v1` observations.
- [ ] Confirm the agent produces valid `agent-command-v1` outputs.
- [ ] Confirm the simulator accepts and applies the agent's commands.

### B. Policy performance

Evaluate the trained PPO agent over multiple episodes and different conditions.

- [ ] Measure temperature discomfort in both rooms.
- [ ] Measure total energy consumption (kWh).
- [ ] Measure total electricity cost (CAD).
- [ ] Measure unnecessary or missing lighting.
- [ ] Measure HVAC equipment switching.
- [ ] Record the simulator's cumulative reward.
- [ ] Check whether the agent maintains reasonable comfort under different occupancy and outdoor-temperature conditions.

### C. Baseline comparison

Compare the trained PPO agent against the rule-based baseline using the same simulator conditions.

- [ ] Use equivalent initial conditions and evaluation scenarios.
- [ ] Compare comfort performance.
- [ ] Compare energy consumption and electricity cost.
- [ ] Compare lighting performance.
- [ ] Compare HVAC switching.
- [ ] Compare cumulative reward.
- [ ] Document where PPO performs better or worse than the baseline.

### D. Results and reporting

- [ ] Run multiple evaluation episodes to avoid relying on a single result.
- [ ] Report average results and variability across episodes.
- [ ] Record the model version and evaluation configuration.
- [ ] Document failures, unexpected behaviour, and limitations.
- [ ] Provide a final evaluation summary to the project team.

**Important:** The simulator is the authoritative source for state transitions, measurements, and scalar rewards. Evaluation should use its results rather than independently calculating a competing reward.
---


**Current registry-default model path:** `reports/ppo_training_004.zip`.
The backend reports this policy as unavailable until that artifact exists and
loads successfully.

**Public inference class:** `SmartHomeAgent`

**Current inference method:** `predict(house_state, deterministic=True)`

**Current command schema:** `agent-command-v1`

**Authoritative state schema:** `house-state-v1`
