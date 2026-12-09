# RL Agent Architecture

## Purpose and scope

The RL Agent develops policies for the simulated two-room smart home (living
room and bedroom). Its objective is to maintain occupant comfort while reducing
electricity use and cost; comfort takes priority over cost.

The RL Agent is responsible for:

- Gymnasium environment integration and RL-specific simulation behavior.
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
├── src/
│   ├── schemas/             # Versioned RL observations, actions, and related manifests
│   ├── env/                 # Gymnasium environment and simulation integration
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

The folders under `src/` are architectural boundaries. Keep them free of
implementation until the corresponding development phase is authorized.

## Python environment and imports

Use the repository-level `.venv` as the shared Python environment; do not
create a second environment under `Backend/RL_Agent`. The `src/` directory is
an explicit Python package root, and imports use the `src.*` namespace, such as
`from src.schemas import ...`. Run RL Agent Python commands with
`Backend/RL_Agent` as the working directory. Do not modify `sys.path` in
application code to make imports work.

From the repository root, verify the environment and import the package with:

```powershell
.\.venv\Scripts\python.exe --version
Push-Location .\Backend\RL_Agent
..\..\.venv\Scripts\python.exe -c "import src.schemas, src.env, src.decode, src.baseline, src.train, src.eval, src.release"
Pop-Location
```

When runnable modules are added, invoke them with `python -m` from the
`Backend/RL_Agent` working directory using the same interpreter.

## Folder responsibilities

| Area | Responsibility |
|---|---|
| `configs/` | Versioned values for comfort bands, safety limits, setpoints, tariff assumptions, reward weights, normalization, seeds, and training parameters. Validate configuration before use. |
| `src/schemas/` | RL-owned, versioned observation/action schemas and normalization manifests. Public schemas that the backend and frontend share should live in a shared-contract location, not be independently redefined here. |
| `src/env/` | Gymnasium interface, simulation state transitions, schedules, lighting/HVAC dynamics, energy use, reward calculation, and training-time safety constraints. Do not include API or persistence logic. |
| `src/decode/` | Deterministic conversion from the internal model action into public light/HVAC commands. Reject or report invalid actions explicitly; do not silently rewrite them. |
| `src/baseline/` | Simple or rule-based policies used for comparison against learned policies. Keep them independent of the PPO training implementation. |
| `src/train/` | PPO configuration and training, seed control, MLflow tracking, metrics, and checkpoint creation. |
| `src/eval/` | Separate training/validation/test evaluation, metrics, and baseline comparisons, including the initially planned 50 fixed held-out test seeds. Evaluation-only metrics must not enter policy observations. |
| `src/release/` | Package trained models with compatible observation manifests, normalization statistics, configuration/version metadata, and checkpoint references. This folder does not train models. |
| `tests/` | Tests for each implemented module, schema compatibility, reproducibility, and project infrastructure. |
| `reports/` | Generated reports, charts, and summaries. These are outputs, not source modules. |

### Responsibilities not yet represented by a folder

The adopted tree does not currently have dedicated locations for two
responsibilities that must remain separate:

- **Observation builder:** Converts validated application state into the
  canonical normalized policy observation. It must not be part of the
  Gymnasium environment. Its module location is still to be agreed.
- **Inference runtime:** Loads a released model and its normalization data,
  predicts deterministically, invokes the decoder, and returns commands with
  optional diagnostics. It must not be mixed into training or evaluation. A
  dedicated module location is still to be agreed before inference is
  implemented.

These are documented gaps, not permission to add directories or implement
inference during the skeleton phase.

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

The Gymnasium environment provides the transition and reward interface used by
training and evaluation. Simulation covers the two rooms, lighting, HVAC,
temperature dynamics, occupancy and sleep schedules, daylight, tariffs, and
energy use. Training uses PPO through Stable-Baselines3. It records
configuration, seeds, dependency versions, reward version, metrics, and
checkpoints.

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
statistics, produces a deterministic action when requested, decodes that action
to public commands, and may attach diagnostics. It does not execute commands,
change application state, or expose PPO/SB3-specific types to the frontend.

## Backend, frontend, and shared-contract boundaries

### Backend

The backend owns application APIs, application and device state, persistence,
command validation and execution, and the final authority for device safety. It
provides state to the observation-builder boundary and receives the agent's
public command recommendations. The Gymnasium simulation must model compatible
safety constraints so training behavior is consistent with deployment, while
the backend independently validates commands before execution.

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

The initial values are configurable assumptions, not final system decisions:

- Awake-and-occupied comfort band: 20–23 °C.
- Sleeping comfort band: 17–20 °C.
- Setpoints: 16–28 °C in 1 °C increments.
- Reward weights: comfort 1.0, light 0.5, cost 0.3, cycling 0.1, invalid 1.0.
- Occupancy and sleep use randomized daily schedules.
- Upcoming occupancy is excluded from the initial observation.
- Electricity prices use CAD/kWh.
- Absolute safety temperature limits are separate from comfort bands.
- Action masking is deferred until dynamically invalid actions are assessed.

Tariff schedule, schedule-generation details, exact safety limits, final schema
versions, and inference diagnostics remain subject to team agreement.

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
