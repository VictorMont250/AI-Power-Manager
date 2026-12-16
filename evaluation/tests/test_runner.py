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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.runner import (  # noqa: E402
    baseline_policy,
    log_to_mlflow,
    ppo_policy,
    run_evaluation,
    translate_step,
)


def make_house_state(living_hvac="heat", bedroom_hvac="off"):
    return {
        "schemaVersion": "house-state-v1",
        "electricity": {"pricePerKwh": 0.2, "currency": "CAD"},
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


def test_log_to_mlflow_logs_trajectory(monkeypatch=None):
    import types
    calls = {"metrics": [], "dicts": {}, "tags": {}}
    fake = types.ModuleType("mlflow")
    fake.set_tracking_uri = lambda uri: None
    fake.set_experiment = lambda name: None
    class Run:
        class info:
            run_id = "test-run-id"
        def __enter__(self): return self
        def __exit__(self, *a): return False
    fake.start_run = lambda run_name=None: Run()
    fake.set_tags = lambda tags: calls["tags"].update(tags)
    fake.set_tag = lambda k, v: calls["tags"].__setitem__(k, v)
    fake.log_metrics = lambda metrics, step=None: calls["metrics"].append((step, metrics))
    fake.log_dict = lambda obj, name: calls["dicts"].__setitem__(name, obj)
    sys.modules["mlflow"] = fake
    try:
        result = run_evaluation(
            FakeEnv(), baseline_policy(FakeBaseline()),
            policy_version="rule-based-baseline-v1",
            scenario="working_weekday", max_steps=4,
            asleep_provider=asleep,
        )
        assert log_to_mlflow(result) == "test-run-id"
    finally:
        del sys.modules["mlflow"]
    traj_steps = [step for step, m in calls["metrics"] if "traj_energy_kwh" in m]
    assert traj_steps == [0, 1, 2, 3]
    assert calls["tags"]["trajectorySteps"] == "4"
    assert len(calls["dicts"]["trajectory.json"]["steps"]) == 4
    assert "scorecard.json" in calls["dicts"]


if __name__ == "__main__":
    test_translate_step_fields()
    test_translate_step_auto_counted()
    test_translate_step_missing_energy_raises()
    test_run_baseline_hand_computed()
    test_run_ppo_asleep_auto_read()
    test_log_to_mlflow_logs_trajectory()
    print("all 6 runner tests passed")
