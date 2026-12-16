"""Evaluation runner for AI Power Manager (evaluation lane).

Runs one policy through the simulator environment, records a trajectory
in scorecard-v1 input format, computes the scorecard, and logs the run
to the shared local MLflow database.

Loop (identical for both policies, so the comparison is fair):

    env = create_environment()                 # Backend/RL_Agent
    obs, info = env.reset(seed=42)
    house_state = env.simulator.get_house_state_v1()
    for step in range(max_steps):
        raw_action = policy(obs, house_state)  # baseline or PPO
        obs, reward, terminated, truncated, info = env.step(raw_action)
        house_state = env.simulator.get_house_state_v1()
        trajectory.append(translate_step(house_state, info, ...))
    scorecard = compute_scorecard(trajectory)

Policy adapters
---------------
- Baseline: ``RuleBasedBaseline.predict(observation, deterministic=True)``
  returns ``(action, None)``; needs normalization means/stds mappings
  over CONTINUOUS_FEATURES (identity stats match create_environment).
- PPO: ``SmartHomeAgent.predict(house_state)["rawAction"]``
  (house-state-v1 dict in, agent-command-v1 dict out; PR #24).

Translation (verified against main Dec 12, 2026)
------------------------------------------------
house-state-v1 rooms is a dict {room_id: {occupied, indoorTempC,
lightOn, hvac: {mode, targetC, running}}}; price is
electricity.pricePerKwh. Simulator info keys: energy_kwh,
variable_electricity_cost_cad, interval_duration_hours,
reward_components. ``asleep`` is not exported in house-state-v1; the
runner reads it from simulator.get_state() so sleeping rooms use the
sleeping comfort band.

Known gaps (documented, never hidden):
1. hvac mode "auto" is not a scorecard-v1 mode; recorded as "fan"
   placeholder for switching counts and counted in auto_hvac_steps.
2. create_environment() hardcodes working_weekday, 15-minute steps,
   max 100 steps. Canonical scenarios S1-S6 are not wired to the
   simulator yet; ``scenario`` is a logging label. 100 x 15 min = 25 h;
   a true week at 15-minute steps is 672 steps.
3. Identity normalization stats; no VecNormalize artifact in PR #24.
4. Scorecard JSON artifact is best-effort: a shared mlflow.db may
   store artifact paths from another machine. Metrics/tags still log.

MLflow: same local DB the backend reads in PR #25
(Backend/RL_Agent/reports/mlflow.db, run from repo root), tags
runType=evaluation (PR #25 filter checks runType first),
policyVersion, scenario; scorecard metrics logged unfiltered. Trajectory is logged as per-step traj_* metrics (energy, price, per-room temp/light/HVAC) plus a trajectory.json artifact, so the API metric-history reader and demo replay can use it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from evaluation.scorecard import Scorecard, compute_scorecard

DEFAULT_SEED = 42
DEFAULT_TRACKING_URI = "sqlite:///Backend/RL_Agent/reports/mlflow.db"
DEFAULT_EXPERIMENT = "smart-home-rl-offline"

_HVAC_SCORECARD_MODES = {"off", "heat", "cool", "fan"}


@dataclass
class EvaluationResult:
    """One policy x one scenario evaluation run."""

    policy_version: str
    scenario: str
    seed: int
    scorecard: Scorecard
    trajectory: list[dict[str, Any]]
    asleep_known: bool
    auto_hvac_steps: int
    stop_reason: str  # "max_steps" | "terminated" | "truncated"
    mlflow_run_id: Optional[str] = None
    reward_components_total: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "scenario": self.scenario,
            "seed": self.seed,
            "scorecard": self.scorecard.as_dict(),
            "asleep_known": self.asleep_known,
            "auto_hvac_steps": self.auto_hvac_steps,
            "stop_reason": self.stop_reason,
            "mlflow_run_id": self.mlflow_run_id,
            "reward_components_total": self.reward_components_total,
        }


def _occupancy(room: Mapping[str, Any], asleep: Optional[bool]) -> str:
    if asleep:
        return "sleeping"
    if room.get("occupied"):
        return "occupied"
    return "unoccupied"


def translate_step(
    house_state: Mapping[str, Any],
    info: Mapping[str, Any],
    *,
    asleep_by_room: Optional[Mapping[str, bool]] = None,
) -> tuple[dict[str, Any], int]:
    """Translate house-state-v1 + simulator info into a scorecard step.

    Real interface (verified Dec 12, 2026 against main):
    house_state = env.simulator.get_house_state_v1() with rooms as a
    dict {room_id: {occupied, indoorTempC, lightOn,
    hvac: {mode, targetC, running}}}, electricity.pricePerKwh.
    info keys: interval_duration_hours, energy_kwh,
    variable_electricity_cost_cad, reward_components.
    Returns (record, auto_hvac_room_count).
    """
    rooms_in = house_state.get("rooms")
    if not isinstance(rooms_in, Mapping) or not rooms_in:
        raise ValueError("house_state['rooms'] missing or not a dict")
    if "energy_kwh" not in info:
        raise ValueError("info['energy_kwh'] missing; cannot score energy")
    electricity = house_state.get("electricity") or {}
    price = electricity.get("pricePerKwh")
    if price is None:
        raise ValueError("house_state electricity.pricePerKwh missing")
    dt_hours = float(info.get("interval_duration_hours", 0.25))

    rooms: dict[str, dict[str, Any]] = {}
    auto_count = 0
    for room_id, room in rooms_in.items():
        if "indoorTempC" not in room:
            raise ValueError(f"room {room_id!r}: indoorTempC missing")
        hvac = room.get("hvac") or {}
        hvac_mode = str(hvac.get("mode", "off")).lower()
        if hvac_mode == "auto":
            auto_count += 1
            hvac_mode = "fan"  # placeholder, counted above; see module doc
        if hvac_mode not in _HVAC_SCORECARD_MODES:
            raise ValueError(f"room {room_id!r}: unknown hvac mode {hvac_mode!r}")
        asleep = None
        if asleep_by_room is not None:
            asleep = bool(asleep_by_room.get(str(room_id), False))
        rooms[str(room_id)] = {
            "temp_c": float(room["indoorTempC"]),
            "occupancy": _occupancy(room, asleep),
            "light_on": bool(room.get("lightOn", False)),
            "hvac_mode": hvac_mode,
            "target_c": (float(hvac["targetC"])
                         if hvac.get("targetC") is not None else None),
            "hvac_running": bool(hvac.get("running", False)),
        }

    record: dict[str, Any] = {
        "dt_hours": dt_hours,
        "rooms": rooms,
        "energy_kwh": float(info["energy_kwh"]),
        "electricity_price_cad_per_kwh": float(price),
    }
    if "variable_electricity_cost_cad" in info:
        record["energy_cost_cad"] = float(info["variable_electricity_cost_cad"])
    return record, auto_count


def baseline_policy(baseline: Any) -> Callable[[Any, Mapping[str, Any]], Any]:
    """Adapt RuleBasedBaseline: observation vector -> raw action."""

    def act(observation: Any, house_state: Mapping[str, Any]) -> Any:
        action, _state = baseline.predict(observation, deterministic=True)
        return action

    return act


def ppo_policy(agent: Any) -> Callable[[Any, Mapping[str, Any]], Any]:
    """Adapt SmartHomeAgent: house_state -> rawAction (deterministic)."""

    def act(observation: Any, house_state: Mapping[str, Any]) -> Any:
        command = agent.predict(house_state, deterministic=True)
        return command["rawAction"]

    return act


def _house_state(env: Any) -> Mapping[str, Any]:
    simulator = getattr(env, "simulator", None)
    if simulator is None or not hasattr(simulator, "get_house_state_v1"):
        raise ValueError("env.simulator.get_house_state_v1() unavailable")
    return simulator.get_house_state_v1()


def _asleep_by_room(env: Any) -> Optional[dict[str, bool]]:
    simulator = getattr(env, "simulator", None)
    if simulator is None or not hasattr(simulator, "get_state"):
        return None
    try:
        state = simulator.get_state()
        return {str(k): bool(v.asleep) for k, v in state.rooms.items()}
    except Exception:
        return None


def run_evaluation(
    env: Any,
    policy: Callable[[Any, Mapping[str, Any]], Any],
    *,
    policy_version: str,
    scenario: str,
    seed: int = DEFAULT_SEED,
    max_steps: int = 100,
    asleep_provider: Optional[Callable[[], Mapping[str, bool]]] = None,
) -> EvaluationResult:
    """Run one policy for up to ``max_steps`` and score the trajectory.

    ``env`` is a SmartHomeEnv (reset/step gymnasium-style).
    ``asleep_provider``, if given, is called after each step and returns
    {room_id: asleep} (e.g. from simulator.get_state()); without it,
    sleeping rooms are scored as occupied and ``asleep_known`` is False.
    """
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    observation, info = env.reset(seed=seed)
    house_state = _house_state(env)

    trajectory: list[dict[str, Any]] = []
    auto_hvac_steps = 0
    stop_reason = "max_steps"
    reward_components_total: dict[str, float] = {}

    for step_index in range(max_steps):
        raw_action = policy(observation, house_state)
        observation, _reward, terminated, truncated, info = env.step(raw_action)
        house_state = _house_state(env)
        asleep_by_room = (
            asleep_provider() if asleep_provider else _asleep_by_room(env)
        )
        record, auto_count = translate_step(
            house_state, info, asleep_by_room=asleep_by_room
        )
        record["step"] = step_index
        try:
            record["raw_action"] = [int(v) for v in raw_action]
        except Exception:
            record["raw_action"] = str(raw_action)
        trajectory.append(record)
        auto_hvac_steps += auto_count
        for key, value in (info.get("reward_components") or {}).items():
            reward_components_total[key] = (
                reward_components_total.get(key, 0.0) + float(value)
            )
        if terminated:
            stop_reason = "terminated"
            break
        if truncated:
            stop_reason = "truncated"
            break

    return EvaluationResult(
        policy_version=policy_version,
        scenario=scenario,
        seed=seed,
        scorecard=compute_scorecard(trajectory),
        trajectory=trajectory,
        asleep_known=_asleep_by_room(env) is not None or asleep_provider is not None,
        auto_hvac_steps=auto_hvac_steps,
        stop_reason=stop_reason,
        reward_components_total=reward_components_total,
    )


def log_to_mlflow(
    result: EvaluationResult,
    *,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> Optional[str]:
    """Log one evaluation run to local MLflow. Returns run_id or None.

    None means mlflow is not installed; the caller must report that
    logging was skipped rather than claim it happened.
    """
    try:
        import mlflow
    except ImportError:
        return None

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    run_name = f"evaluation-{result.policy_version}-{result.scenario}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "runType": "evaluation",
                "policyVersion": result.policy_version,
                "scenario": result.scenario,
                "seed": str(result.seed),
                "stopReason": result.stop_reason,
            }
        )
        card = result.scorecard
        mlflow.log_metrics(
            {
                "total_reward": card.total_reward,
                "energy_kwh": card.energy_kwh,
                "energy_cost_cad": card.energy_cost_cad,
                "discomfort_total_c_hours": card.discomfort_total_c_hours,
                "lighting_waste_room_hours": card.lighting_waste_room_hours,
                "hvac_switching_starts": float(card.hvac_switching_starts),
                "invalid_actions": float(card.invalid_actions),
            }
        )
        # Trajectory: per-step metrics so the API/frontend metric-history
        # reader can chart the run, plus the full trajectory artifact
        # for demo replay. Metric names are stable: traj_*.
        for step, record in enumerate(result.trajectory):
            metrics = {
                "traj_energy_kwh": float(record["energy_kwh"]),
                "traj_price_cad_per_kwh": float(
                    record["electricity_price_cad_per_kwh"]),
            }
            if "energy_cost_cad" in record:
                metrics["traj_energy_cost_cad"] = float(
                    record["energy_cost_cad"])
            for room_id, room in record["rooms"].items():
                metrics[f"traj_{room_id}_temp_c"] = float(room["temp_c"])
                metrics[f"traj_{room_id}_light_on"] = (
                    1.0 if room["light_on"] else 0.0)
                metrics[f"traj_{room_id}_hvac_running"] = (
                    0.0 if room["hvac_mode"] == "off" else 1.0)
            mlflow.log_metrics(metrics, step=step)
        mlflow.set_tag("trajectorySteps", str(len(result.trajectory)))
        try:
            mlflow.log_dict(result.as_dict(), "scorecard.json")
            mlflow.log_dict(
                {
                    "policy_version": result.policy_version,
                    "scenario": result.scenario,
                    "seed": result.seed,
                    "steps": result.trajectory,
                },
                "trajectory.json",
            )
        except Exception as exc:  # artifact path may point at another machine
            print(f"scorecard/trajectory artifact not logged: {exc}")
        result.mlflow_run_id = run.info.run_id
        return run.info.run_id


def compare(results: Sequence[EvaluationResult]) -> dict[str, Any]:
    """Side-by-side summary dict for baseline vs PPO (same scenario/seed)."""
    return {
        f"{r.policy_version}/{r.scenario}": r.scorecard.as_dict()
        for r in results
    }


if __name__ == "__main__":  # pragma: no cover - manual run in repo checkout
    # Expected run context: repo root, PYTHONPATH=Backend/RL_Agent:.
    # PR #24 must be merged (or branch checked out) for SmartHomeAgent
    # and reports/ppo_training.zip.
    from pathlib import Path

    from src.baseline.rule_based import RuleBasedBaseline
    from src.env.observation_mapper import CONTINUOUS_FEATURES, ObservationMapper
    from src.train.offline_environment import create_environment

    # Identity normalization, matching create_environment()'s mapper.
    means = {name: 0.0 for name in CONTINUOUS_FEATURES}
    stds = {name: 1.0 for name in CONTINUOUS_FEATURES}

    results = []
    baseline_result = run_evaluation(
        create_environment(),
        baseline_policy(
            RuleBasedBaseline(normalization_means=means, normalization_stds=stds)
        ),
        policy_version="rule-based-baseline-v1",
        scenario="working_weekday",
    )
    results.append(baseline_result)

    model_path = Path("Backend/RL_Agent/reports/ppo_training.zip")
    if model_path.is_file():
        from src.interface.agent import SmartHomeAgent

        agent = SmartHomeAgent(
            model_path,
            ObservationMapper(normalization_means=means, normalization_stds=stds),
        )
        ppo_result = run_evaluation(
            create_environment(),
            ppo_policy(agent),
            policy_version="ppo-training-001",
            scenario="working_weekday",
        )
        results.append(ppo_result)
    else:
        print(f"PPO model not found at {model_path}; baseline only.")

    for result in results:
        run_id = log_to_mlflow(result)
        print(json.dumps(result.as_dict(), indent=2))
        print(f"mlflow_run_id={run_id}")
