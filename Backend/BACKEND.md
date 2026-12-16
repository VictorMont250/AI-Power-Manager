# Backend overview

The backend validates requests, selects and invokes policies, advances the
simulator for demo and evaluation runs, and exposes run data to the frontend.
The simulator owns physical state transitions, safety enforcement, energy
measurements, and scalar reward. The frontend does not call PPO directly or
implement simulator dynamics.

## Services

| Module | Default port | Responsibility |
|---|---:|---|
| [`api.py`](api.py) | 8137 | Legacy energy-data API and dashboard: weather/tariff data, energy estimates, physics model, occupancy scenarios, and the separate Random Forest energy predictor. |
| [`mvp_api.py`](mvp_api.py) | 8138 | MVP policy and run APIs: seeded demo playback, policy-demo orchestration through the shared simulator, policy availability, MLflow-backed run data, and evaluation trajectory retrieval. |

These are separate HTTP services. The legacy `/api/v1/*` data simulator and
the MVP policy-demo routes are related project components, but they are not
the same simulator implementation. In particular,
`POST /api/mvp/policy-demo/run` uses the shared `Backend/simulator` package and
the evaluation policy registry.

## Policy-demo flow

1. The frontend requests available policies and occupancy profiles.
2. The backend validates the selected policy, profile, seed, and playback
   window.
3. The policy registry loads each available PPO release once per backend
   process. Missing or unloadable model files are reported as unavailable;
   the backend does not silently substitute the rule-based baseline.
4. The evaluation runner obtains the current `house-state-v1`, maps it for
   inference, decodes the action, and advances the simulator.
5. The backend returns a paged trajectory containing the observation,
   decision, transition result, and scorecard data.

The current frontend playback is stateless and paged over HTTP. Its session ID
encodes the selected policy, scenario, seed, and optional start date; the
backend does not maintain a persistent session or stream updates over
WebSocket/SSE.

## Main MVP routes

| Method and route | Purpose |
|---|---|
| `GET /health` | Service status and advertised schemas. |
| `GET /api/mvp/policy-demo/policies` | Registered baseline and PPO policies with availability information. |
| `GET /api/mvp/policy-demo/scenarios` | Occupancy profiles available for policy playback. |
| `POST /api/mvp/policy-demo/run` | Run/replay a selected policy through the shared simulator. |
| `GET /api/mvp/runs` | List MLflow runs or retrieve a run and bounded metric history. |
| `GET /api/mvp/runs/trajectory` | Retrieve a saved evaluation trajectory page. |
| `POST /api/mvp/demo/run` | Seeded legacy-data-API playback, distinct from the policy-demo route. |

See the [API guide](README.md) for the legacy `/api/v1/*` endpoints, request
examples, and detailed policy-demo response contracts. See the [RL/backend
integration guide](../RL_Agent/README_BACKEND_INTEGRATION.md) for inference,
training, and model validation.

## Local development

Install the RL Agent and simulator dependencies from `Backend/RL_Agent`:

```bash
../../.venv/bin/python -m pip install -r requirements-dev.txt
```

Start the MVP API from `Backend/API` with the repository root on `PYTHONPATH`:

```bash
PYTHONPATH=../.. ../../.venv/bin/python mvp_api.py
```

Set `MVP_API_PORT` to change the default port. The run API reads its MLflow
SQLite database from `MLFLOW_DB_PATH`, defaulting to
`Backend/RL_Agent/reports/mlflow.db`. A database contains run metadata;
evaluation replay also requires the referenced trajectory artifacts to remain
available in the MLflow artifact store.

To run the MVP API tests from `Backend/API`:

```bash
PYTHONPATH=../RL_Agent:../.. ../../.venv/bin/python -m unittest test_mvp_api
```

## Ownership and limitations

- The simulator owns transitions, occupancy/activity state, safety, energy,
  and reward.
- Backend owns request validation, policy loading/invocation, simulator
  orchestration, run retrieval, and error responses.
- Frontend controls playback and presents backend responses; it does not
  issue one policy inference request per simulation step.
- The legacy API retains prototype scenarios and behavior. Where these differ
  from the approved MVP contracts, [`MVP_REQUIREMENTS.md`](../../MVP_REQUIREMENTS.md)
  is authoritative.
- The MVP policy demo is a deterministic replay, not a persistent live
  session. Production deployment, concurrency/load behavior, and final policy
  performance claims require separate validation.
