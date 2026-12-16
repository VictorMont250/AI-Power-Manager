"""Tests for evaluation/runner.py using a fake env (no simulator needed).

Hand-computed expectations:
- 4 steps, dt 0.25 h, price 0.2 CAD/kWh, energy 0.5 kWh/step
  -> energy 2.0 kWh, cost 0.4 CAD
- living occupied at 19 C (band 20-23): below 1.0 * 0.25 * 4 = 1.0 C*h
- bedroom sleeping at 21 C (band 17-20): above 1.0 * 0.25 * 4 = 1.0 C*h
  (only when asleep is provided; without it bedroom occupied 21 C is
  inside 20-23, so above = 0)
- lighting waste: bedroom light on while sleeping is not waste;
  living light on while occupied is not waste -> 0
- switching: living hvac off -> heat at step 2 = 1 start
- reward = -(1.0*2.0/2 + 0.3*0.4/1 + 0.5*0/1 + 0.1*1/2)
         = -(1.0 + 0.12 + 0 + 0.05) = -1.17
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "Backend" / "RL_Agent"),
)

import evaluation.runner as runner  # noqa: E402
from evaluation.runner import (  # noqa: E402
    baseline_policy,
    log_to_mlflow,
    ppo_policy,
    run_evaluation,
    translate_step,
)
from rl_agent.interface import policy_registry  # noqa: E402
from rl_agent.train import offline_environment  # noqa: E402


def make_house_state(living_hvac="heat", bedroom_hvac="off"):
    return {
        "schemaVersion": "house-state-v1",
        "simulation": {
            "step": 0,
            "timestamp": "2026-01-15T07:00:00+00:00",
            "timeZone": "UTC",
            "timeStepMinutes": 15,
            "outdoorTempC": 5.0,
        },
        "electricity": {"pricePerKwh": 0.2, "currency": "CAD"},
        "household": {"anyoneHome": True},
        "rooms": {
            "living": {"occupied": True, "indoorTempC": 19.0,
                       "lightOn": True,
                       "hvac": {"mode": living_hvac, "targetC": 21.0,
                                "running": living_hvac != "off"}},
            "bedroom": {"occupied": True, "indoorTempC": 21.0,
                        "lightOn": True,
                        "hvac": {"mode": bedroom_hvac, "targetC": 18.0,
                                 "running": False}},
        },
    }


def make_info():
    return {
        "interval_duration_hours": 0.25,
        "energy_kwh": 0.5,
        "variable_electricity_cost_cad": 0.1,
        "reward_components": {"comfort": -0.1, "light": 0.0,
                              "energy_cost": -0.02, "cycling": 0.0},
        "translated_command": SimpleNamespace(
            requested_state={
                "living": {
                    "lightOn": True,
                    "hvacMode": "heat",
                    "targetC": 21.0,
                },
                "bedroom": {
                    "lightOn": True,
                    "hvacMode": "off",
                },
            },
            commands=[
                {
                    "type": "set_hvac",
                    "room": "living",
                    "mode": "heat",
                    "targetC": 21.0,
                },
            ],
        ),
    }


class FakeRoom:
    def __init__(self, asleep):
        self.asleep = asleep


class FakeState:
    rooms = {"living": FakeRoom(False), "bedroom": FakeRoom(True)}


class FakeSimulator:
    def __init__(self, env):
        self.env = env

    def get_house_state_v1(self):
        return make_house_state(living_hvac=self.env.hvac)

    def get_state(self):
        return FakeState()


class FakeEnv:
    def __init__(self, steps=4):
        self.steps = steps
        self.count = 0
        self.hvac = "off"
        self.simulator = FakeSimulator(self)

    def reset(self, seed=None):
        self.count = 0
        self.hvac = "off"
        return [0.0], {}

    def step(self, action):
        self.count += 1
        self.hvac = "off" if self.count == 1 else "heat"
        done = self.count >= self.steps
        return [0.0], -0.12, done, False, make_info()


class FakeBaseline:
    def predict(self, observation, deterministic=True):
        return [1, 1, 10, 1, 0, 4], None


class FakeAgent:
    def predict(self, house_state, deterministic=True):
        assert deterministic is True
        return {"rawAction": [1, 1, 10, 1, 0, 4]}


def asleep():
    return {"living": False, "bedroom": True}


def test_translate_step_fields():
    record, auto = translate_step(make_house_state(), make_info(),
                                  asleep_by_room=asleep())
    assert auto == 0
    assert record["rooms"]["living"]["temp_c"] == 19.0
    assert record["rooms"]["living"]["occupancy"] == "occupied"
    assert record["rooms"]["bedroom"]["occupancy"] == "sleeping"
    assert record["energy_kwh"] == 0.5
    assert record["electricity_price_cad_per_kwh"] == 0.2
    assert record["energy_cost_cad"] == 0.1


def test_translate_step_auto_counted():
    _record, auto = translate_step(make_house_state(living_hvac="auto"),
                                   make_info())
    assert auto == 1


def test_translate_step_missing_energy_raises():
    info = make_info()
    del info["energy_kwh"]
    try:
        translate_step(make_house_state(), info)
    except ValueError as exc:
        assert "energy_kwh" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_run_baseline_hand_computed():
    result = run_evaluation(
        FakeEnv(), baseline_policy(FakeBaseline()),
        policy_version="rule-based-baseline-v1",
        scenario="working_weekday", max_steps=4,
        asleep_provider=asleep,
    )
    card = result.scorecard
    assert result.asleep_known is True
    assert result.stop_reason == "terminated"
    assert card.steps == 4
    assert abs(card.energy_kwh - 2.0) < 1e-9
    assert abs(card.energy_cost_cad - 0.4) < 1e-9
    assert abs(card.discomfort_below_c_hours - 1.0) < 1e-9
    assert abs(card.discomfort_above_c_hours - 1.0) < 1e-9
    assert card.lighting_waste_room_hours == 0.0
    assert card.hvac_switching_starts == 1
    assert abs(card.total_reward - (-1.17)) < 1e-9
    assert abs(result.reward_components_total["comfort"] - (-0.4)) < 1e-9
    assert len(result.decision_trace) == 4
    first_step = result.decision_trace[0]
    assert first_step["decision"]["rawAction"] == [1, 1, 10, 1, 0, 4]
    assert first_step["decision"]["commands"][0]["room"] == "living"
    assert first_step["state"]["schemaVersion"] == "house-state-v1"
    assert first_step["nextState"]["schemaVersion"] == "house-state-v1"
    assert first_step["outcome"]["energyKwh"] == 0.5


def test_log_to_mlflow_saves_the_trajectory_artifact():
    result = run_evaluation(
        FakeEnv(), baseline_policy(FakeBaseline()),
        policy_version="rule-based-baseline-v1",
        scenario="working_weekday", max_steps=2,
    )
    run_context = MagicMock()
    run_context.__enter__.return_value.info.run_id = "evaluation-run-id"
    mlflow = SimpleNamespace(
        set_tracking_uri=MagicMock(),
        set_experiment=MagicMock(),
        start_run=MagicMock(return_value=run_context),
        set_tags=MagicMock(),
        log_metrics=MagicMock(),
        log_dict=MagicMock(),
    )

    with patch.dict(sys.modules, {"mlflow": mlflow}):
        run_id = log_to_mlflow(result)

    logged = {
        call.args[1]: call.args[0]
        for call in mlflow.log_dict.call_args_list
    }
    assert run_id == "evaluation-run-id"
    assert logged["trajectory.json"]["schemaVersion"] == "evaluation-trajectory-v1"
    assert len(logged["trajectory.json"]["steps"]) == 2
    mlflow.set_tags.assert_called_once()
    assert mlflow.set_tags.call_args.args[0]["trajectorySteps"] == "2"
    trajectory_metrics = [
        call
        for call in mlflow.log_metrics.call_args_list
        if "traj_energy_kwh" in call.args[0]
    ]
    assert [call.kwargs["step"] for call in trajectory_metrics] == [0, 1]


def test_run_ppo_asleep_auto_read():
    result = run_evaluation(
        FakeEnv(), ppo_policy(FakeAgent()),
        policy_version="ppo-training-001",
        scenario="working_weekday", max_steps=4,
    )
    # asleep auto-read from simulator.get_state()
    assert result.asleep_known is True
    assert abs(result.scorecard.discomfort_above_c_hours - 1.0) < 1e-9
    assert abs(result.scorecard.discomfort_below_c_hours - 1.0) < 1e-9


@pytest.mark.parametrize(
    ("available_versions", "expected_versions", "unavailable_versions"),
    [
        (
            (),
            (policy_registry.BASELINE_POLICY_VERSION,),
            (
                policy_registry.PREVIOUS_PPO_POLICY_VERSION,
                policy_registry.SECOND_PPO_POLICY_VERSION,
                policy_registry.PPO_POLICY_VERSION,
            ),
        ),
        (
            (policy_registry.PREVIOUS_PPO_POLICY_VERSION,),
            (
                policy_registry.BASELINE_POLICY_VERSION,
                policy_registry.PREVIOUS_PPO_POLICY_VERSION,
            ),
            (
                policy_registry.SECOND_PPO_POLICY_VERSION,
                policy_registry.PPO_POLICY_VERSION,
            ),
        ),
        (
            (
                policy_registry.PREVIOUS_PPO_POLICY_VERSION,
                policy_registry.SECOND_PPO_POLICY_VERSION,
                policy_registry.PPO_POLICY_VERSION,
            ),
            (
                policy_registry.BASELINE_POLICY_VERSION,
                policy_registry.PREVIOUS_PPO_POLICY_VERSION,
                policy_registry.SECOND_PPO_POLICY_VERSION,
                policy_registry.PPO_POLICY_VERSION,
            ),
            (),
        ),
    ],
)
def test_main_evaluates_baseline_and_available_ppo_releases(
    monkeypatch,
    capsys,
    available_versions,
    expected_versions,
    unavailable_versions,
):
    registry = SimpleNamespace(
        agents={version: object() for version in available_versions},
        ppo_errors={
            version: f"checkpoint missing for {version}"
            for version in unavailable_versions
        },
        policy=lambda version: version,
    )
    monkeypatch.setattr(
        policy_registry,
        "EvaluationPolicyRegistry",
        lambda _model_path: registry,
    )
    monkeypatch.setattr(
        offline_environment,
        "create_environment",
        lambda: object(),
    )
    run_evaluation_mock = MagicMock(
        return_value=SimpleNamespace(as_dict=lambda: {}),
    )
    monkeypatch.setattr(
        runner,
        "run_evaluation",
        run_evaluation_mock,
    )
    log_to_mlflow_mock = MagicMock(return_value="evaluation-run-id")
    monkeypatch.setattr(runner, "log_to_mlflow", log_to_mlflow_mock)

    runner.main()

    evaluated_versions = tuple(
        call.kwargs["policy_version"]
        for call in run_evaluation_mock.call_args_list
    )
    assert evaluated_versions == expected_versions
    assert all(
        call.kwargs["scenario"] == "working_weekday"
        for call in run_evaluation_mock.call_args_list
    )
    output = capsys.readouterr().out
    for version in unavailable_versions:
        assert f"{version}: checkpoint missing for {version}; skipped." in output
    assert log_to_mlflow_mock.call_count == len(expected_versions)


if __name__ == "__main__":
    test_translate_step_fields()
    test_translate_step_auto_counted()
    test_translate_step_missing_energy_raises()
    test_run_baseline_hand_computed()
    test_run_ppo_asleep_auto_read()
    test_log_to_mlflow_saves_the_trajectory_artifact()
    print("six runner smoke checks passed")
