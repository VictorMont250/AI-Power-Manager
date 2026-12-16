# RL Agent Architecture

## Purpose and scope

The RL Agent develops policies for the simulated two-room smart home (living
room and bedroom). Its objective is to maintain occupant comfort while reducing
electricity use and cost; comfort takes priority over cost.

The RL Agent is responsible for:

- Gymnasium adapter integration with the authoritative simulator.
- RL observation and action representations.
- Reward calculation.
- PPO training, experiment tracking, evaluation, and model release.
- Deterministic inference and decoding model actions into public commands.

It does not own application APIs, persistent application state, command
execution, or frontend rendering.

## Project structure

```text
RL_Agent/
├── configs/                 # Versioned environment, reward, and experiment settings
├── rl_agent/
│   ├── schemas/             # Versioned RL observations, actions, and related manifests
│   ├── env/                 # Gymnasium adapter over the authoritative simulator
│   │   └── observation_mapper.py # RL-owned state-to-numeric observation mapping
│   ├── decode/              # Raw model action to public command conversion
│   ├── baseline/            # Non-PPO policies for comparison
│   ├── train/               # PPO training and experiment tracking
│   ├── eval/                # Policy evaluation and baseline comparisons
│   └── release/             # Model bundles and release metadata
├── tests/                   # Unit and infrastructure tests
├── reports/                 # Generated experiment reports and visualizations
├── requirements.txt         # Curated direct dependencies
├── requirements-dev.txt     # Test/development dependencies
├── requirements.lock        # Locked environment for reproducibility
├── architecture.md          # This document
└── AGENTS.md                # Development rules
```

The folders under `rl_agent/` are architectural boundaries. Keep them free of
implementation until the corresponding development phase is authorized.

## Python environment and imports

Use the repository-level `.venv` as the shared Python environment; do not
create a second environment under `Backend/RL_Agent`. Install the RL Agent
project in editable mode from `Backend/RL_Agent`; imports use the unique
`rl_agent.*` namespace, such as `from rl_agent.schemas import ...`. Run RL
Agent Python commands with `Backend/RL_Agent` as the working directory. Do not
modify `sys.path` in application code to make imports work.

From the repository root, verify the environment and import the package with:

```powershell
.\.venv\Scripts\python.exe --version
Push-Location .\Backend\RL_Agent
..\..\.venv\Scripts\python.exe -m pip install -e .
..\..\.venv\Scripts\python.exe -c "import rl_agent.schemas, rl_agent.env, rl_agent.decode, rl_agent.baseline, rl_agent.train, rl_agent.interface, rl_agent.reward"
Pop-Location
```

When runnable modules are added, invoke them with `python -m` from the
`Backend/RL_Agent` working directory using the same interpreter.
The unique package name prevents collisions with generic names such as `src`
when the agent is imported into the backend process.

## Folder responsibilities

| Area | Responsibility |
|---|---|
| `configs/` | Versioned values for comfort bands, safety limits, setpoints, tariff assumptions, reward weights, normalization, seeds, and training parameters. Validate configuration before use. |
| `rl_agent/schemas/` | RL-owned, versioned observation/action schemas and normalization manifests. The internal `action-space-v1` is approved by MVP §4. Keep public schemas shared by Backend and Frontend in their shared-contract source; do not redefine them here. |
| `rl_agent/env/` | Gymnasium adapter that translates authoritative simulator states/actions to the RL algorithm interface and consumes the simulator-provided reward. `rl_agent/env/observation_mapper.py` is the separate mapper owned by the RL Agent/training team. Do not reimplement simulator transitions, schedules, device dynamics, reward calculation, energy use, or safety constraints. Do not include API or persistence logic. |
| `rl_agent/decode/` | Deterministically decode internal `action-space-v1` values against current controls. The decoder may produce the proposed `policy-decision-v1` shape, but public command fields and update semantics remain subject to Backend/Simulator approval. Preserve the raw action and reject invalid internal actions; do not silently rewrite them. |
| `rl_agent/reward/` | RL-owned diagnostic/reporting adapters for approved `reward-v1` raw components. The simulator owns scalar reward calculation and must not be replaced by an RL-side scalar calculation. `env_adapter.py` converts authoritative simulator interval measurements for diagnostics; the mock builder fails explicitly because the mock lacks required measurements. |
| `rl_agent/baseline/` | Simple or rule-based policies used for comparison against learned policies. Keep them independent of the PPO training implementation. |
| `rl_agent/train/` | PPO configuration and training, seed control, MLflow tracking, metrics, and checkpoint creation. |
| `rl_agent/eval/` | Separate training/validation/test evaluation, metrics, and baseline comparisons, including the initially planned 50 fixed held-out test seeds. Evaluation-only metrics must not enter policy observations. |
| `rl_agent/release/` | Package trained models with compatible observation manifests, normalization statistics, configuration/version metadata, and checkpoint references. This folder does not train models. |
| `tests/` | Tests for each implemented module, schema compatibility, reproducibility, and project infrastructure. |
| `reports/` | Generated reports, charts, and summaries. These are outputs, not source modules. |

`rl_agent/baseline/rule_based.py` contains a development-only rule baseline. It
consumes the same normalized `observation-v1` vector as PPO and returns the
approved six-component `action-space-v1` action. Its defaults mirror the API
demo policy: occupied rooms use their day/night normal target, vacant rooms
while someone is home use a 2 °C setback, and a vacant house uses the 16 °C
away floor. Lights turn on only in occupied rooms during configured lighting
hours. HVAC heats or cools outside the 0.5 °C deadband; inside it, the policy
keeps the current mode if HVAC is running and otherwise requests `off`. Default
targets and lighting hours match the current API demo settings. All parameters
for this rule policy are configurable. The internal `action-space-v1` encoding
is approved; baseline parameters remain development assumptions, and the
simulator, reward, evaluation, training-permission, and public-command
contracts remain open. Supply the same saved normalization statistics used by
the observation mapper. This policy does not implement simulator dynamics,
reward calculation, command execution, or PPO.

### Responsibilities not yet represented by a folder

The adopted tree does not currently have a dedicated location for inference:

- **Observation mapper:** `rl_agent/env/observation_mapper.py` is owned by the RL
  Agent/training team. It converts the authoritative simulator state into the
  policy's approved numerical observation. The Gymnasium environment calls the
  mapper but does not contain mapping logic.
- **Inference runtime:** Loads a released model and its normalization data,
  predicts deterministically, invokes the decoder, and returns commands with
  optional diagnostics. It must not be mixed into training or evaluation. A
  dedicated module location is still to be agreed before inference is
  implemented.

These are documented gaps, not permission to implement the inference runtime
during the skeleton phase.

## Dependency direction

```text
configs ───────────────┐
schemas ───────────────┼──> env ───> train
                       │       ├──> eval <── baseline
                       │       └──> baseline
schemas ───────────────────> decode
schemas + model artifacts ─> release
```

Dependency rules:

- Schemas should not depend on the environment, training, or application API.
- The environment may use schemas and validated configuration, but must not
  depend on training or release code.
- The decoder depends on the internal action and public command definitions,
  not on PPO implementation details.
- Public command semantics follow section 4 of `MVP_REQUIREMENTS.md`. The
  internal `action-space-v1` and public HVAC target validation are approved.
  Command-update decisions remain open until Backend and Simulator/environment
  confirm them.
- PPO pipeline scaffolding is owned by `rl_agent/train/`. It validates the approved
  internal action dimensions, creates SB3 callbacks/checkpoints, wraps
  model save/load, and prepares MLflow runs. It must not start training or
  assume approved observations/rewards/simulator/episode specifications.
  `PPOTrainingPipeline.train()` is intentionally guarded by explicit approval
  flags and remains blocked by default.
- Training depends on the environment, schemas, configuration, and model
  persistence/release interfaces.
- Evaluation depends on the environment, schemas, configuration, baselines, and
  released or in-memory models; it must not alter training data or held-out
  seeds.
- Release packaging consumes compatible model artifacts and manifests; it does
  not start training.
- The observation builder will consume shared application-state contracts and
  RL observation schemas, but must not import Gymnasium environment internals.
- Inference will consume a released model, normalization data, schemas, and the
  decoder. Its precise module location remains an open structural decision.

## Separation of execution concerns

### Simulation and training

The authoritative simulator defined by `MVP_REQUIREMENTS.md` provides state
transitions, safety enforcement, energy use, and reward for training,
evaluation, and demo. The Simulator/environment team owns and maintains this
implementation; Backend owns public command validation and session
orchestration. The Gymnasium adapter translates simulator states and actions
to the RL algorithm interface and consumes the simulator's scalar reward; it
must not reproduce simulator dynamics or calculate a competing reward.
Training records configuration, seeds, dependency versions, reward version,
metrics, and checkpoints.

The required simulator boundary is documented in
[`MVP_REQUIREMENTS.md`](../../MVP_REQUIREMENTS.md#authoritative-simulator-boundary):
seeded `reset` returns the initial `house-state-v1` state and info; `step`
accepts validated commands and returns the next state, scalar reward,
`terminated`, `truncated`, and info. The interface shape is set, but the
maintained simulator, concrete command/info types, scenario options, and
explicitly defined terminal conditions still require Simulator/environment
and Backend confirmation. This implementation configures the simulator and
offline RL training for 60-minute intervals; other evaluation/demo callers can
set their own `step_duration_minutes` when constructing the simulator.
Invalid commands and failed transitions must not
partially modify state or advance time. The `info` mapping includes reward
measurements, `reward-v1`, and relevant diagnostics.

`max_episode_steps` is an approved optional reset option. The simulator keeps
a configured default horizon and accepts `reset(options={"max_episode_steps":
N})` to override it. The value must be a positive integer and reaching the
configured horizon returns `truncated=True`.

The RL Agent's [`configs/training_environment.yaml`](configs/training_environment.yaml)
sets 60-minute steps and a 168-step episode (one simulated week). The offline
training factory uses both values when constructing the simulator and passes
the episode horizon through `SmartHomeEnv.reset(options={"max_episode_steps":
168})`. `ppo.total_timesteps` remains the overall training budget and is not
the episode horizon. PPO `gamma` remains configured at `0.99`; because gamma
applies per decision, the prior 15-minute discount rate would correspond to
approximately `0.99 ** 4 = 0.9606` per hourly decision. Re-evaluate that choice
for hourly training rather than changing it automatically.

Within an hourly action interval, HVAC runtime follows thermostat crossings:
heating/cooling starts beyond the existing 0.5 °C deadband and continues until
the requested target is reached. The simulator integrates the first-order RC
model analytically between schedule or thermostat boundaries, measures actual
HVAC on-time for energy/cost, and aggregates room measurements over those
subintervals. The reward formula and simulator ownership of scalar reward are
unchanged.

The policy observation contains only the agreed state features. Do not include
evaluation-only comfort scores, bills, cumulative rewards, or future occupancy
information unless a later version explicitly approves them.

### Evaluation

Training, validation, and held-out test seeds are kept separate. The initial
baseline comparison uses 50 fixed held-out test seeds. Evaluation is
deterministic where applicable and reports results without feeding evaluation
metrics back into policy observations.

### Inference

Inference is a serving boundary over a released model, not a training job. It
accepts a canonical observation, applies the matching saved normalization
statistics, produces a deterministic action when requested, and decodes that
action using approved internal `action-space-v1`. Public command serialization
and update semantics remain pending Backend/Simulator approval. Inference does
not execute commands, change application state, or expose PPO/SB3-specific
types to the frontend.

## Backend, frontend, and shared-contract boundaries

### Backend

The backend owns application APIs, application state, persistence, public
command validation, and session orchestration. It provides state to the
observation-builder boundary and receives the agent's public command
recommendations. The Simulator/environment owns physical transitions and
safety enforcement. The Gymnasium adapter uses the authoritative simulator's
transitions and safety constraints; it does not duplicate them.

### Frontend

The frontend owns dashboards, simulation controls, and presentation of room
state, runs, policies, energy, cost, comfort, and evaluation results. It
consumes backend/public response types and must not depend on PPO, PyTorch,
Gymnasium, or Stable-Baselines3.

### Shared contracts

Application house/room state, room identifiers, public lighting/HVAC commands,
public inference response wrappers, simulation/run status, and telemetry should
have one shared contract source for backend and frontend use. Do not duplicate
these public definitions inside RL_Agent.

RL-specific normalized observations, raw model actions, reward configuration,
normalization manifests, and internal diagnostics remain RL-owned. Public
command objects are independent of PPO and SB3.

### Decision boundaries

The following decisions are approved; remaining open items are identified
explicitly:

- Approved `reward-v1` discomfort bands: occupied-awake 20–23 °C and
  occupied-sleeping 17–20 °C. Unoccupied rooms contribute zero discomfort.
- Approved internal `action-space-v1` HVAC setpoints: 16–28 °C in 0.5 °C
  increments. This does not finalize public command validation or simulator
  target semantics.
- Approved `reward-v1` weights: discomfort 1.0, energy cost 0.3, lighting
  mismatch 0.5, and equipment switching 0.1.
- Approved `reward-v1` normalization scales: discomfort 2 °C·h, energy cost
  1 CAD, lighting mismatch 1 room-hour, and equipment switching 2 starts.
  No clipping is approved.
- `reward-v1` penalizes both unnecessary and missing lighting when a room is
  occupied and awake. Energy cost is actual variable electricity cost in CAD,
  excluding fixed charges. Equipment switching counts HVAC false-to-true
  running transitions; mode changes while already running are not starts.
- The simulator calculates the scalar reward after each successful completed
  interval. The RL Agent must not calculate a competing scalar reward.
- Occupancy uses only fixed profiles approved in `MVP_REQUIREMENTS.md`.
  Randomize among profiles or within a profile only where the MVP permits it,
  using seeded randomness. Do not invent occupancy behavior; profile
  definitions and permitted variation remain subject to MVP approval.
- Upcoming occupancy is excluded from the initial observation.
- Electricity prices use CAD/kWh.
- The approved minimum indoor-temperature safety limit is 15 °C for every
  occupancy scenario; it is separate from comfort bands. Normal dynamics that
  would fall below 15 °C trigger emergency heating. Emergency-heating energy
  and variable cost enter interval measurements and reward, and the intervention
  is recorded in simulator diagnostics.
  `RoomDynamicsConfig.heating_power` is HVAC thermal output and
  `SmartHomeSimulator.hvac_power_watts` is HVAC electrical input. The simulator
  derives emergency-heating runtime from required thermal energy and thermal
  output, then derives electrical consumption from runtime and electrical input.
- Every known HVAC unit appears in interval measurements. An empty transitions
  tuple means no running-start transitions occurred; empty unit collections
  are invalid and missing measurements are not zero.
- Reaching the configured episode horizon returns `truncated=True`.
  `terminated=True` is reserved for an explicitly defined terminal condition.
- Action masking is deferred until dynamically invalid actions are assessed.

Tariff schedule, schedule-generation details, additional safety limits, final
schema versions, and inference diagnostics remain subject to team agreement.

## Libraries

Use the curated direct dependencies in `requirements.txt`; keep the complete
resolved environment in `requirements.lock`. The lockfile is for reproducible
installation, not a substitute for documenting direct dependencies.
`requirements.txt` mirrors the explicitly installed packages:
`stable-baselines3[extra]`, `sb3-contrib`, `gymnasium`, `numpy`, `pandas`,
`mlflow`, `pyyaml`, and `pydantic`. Its version pins match the current lockfile.
Transitive dependencies such as PyTorch and Matplotlib are resolved by pip from
the declared packages rather than duplicated as direct requirements.

| Library | Intended responsibility |
|---|---|
| Stable-Baselines3 | PPO training and model implementation |
| sb3-contrib | MaskablePPO only if action masking is later justified |
| Gymnasium | RL environment interface |
| PyTorch | Numerical/model backend used by Stable-Baselines3 |
| NumPy | Numerical calculations and observation/action arrays |
| Pandas | Tariff tables, simulation data, and analysis |
| MLflow | Experiment tracking and artifact metadata |
| PyYAML | Configuration loading |
| Pydantic | Schema and configuration validation |
| pytest | Test discovery and execution; not part of the specified direct install command |
| Matplotlib | Training/evaluation visualizations; installed transitively by Stable-Baselines3 |
| Astral | Optional sunrise/sunset calculations; present in the current lock, but not part of the specified direct install command |

Do not add dependencies without documenting why they are necessary. `sb3-contrib`
is not required for the initial PPO implementation unless action masking is
selected.
