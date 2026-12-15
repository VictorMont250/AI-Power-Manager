"""Tests that evaluation runs save a trajectory that really replays.

Uses a small deterministic fake simulator (seeded RNG, house-state-v1
shape), so it runs without the RL_Agent package. Run from repo root:

    python -m pytest evaluation/test_runner_replay.py
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evaluation.runner import (
    TRAJECTORY_SCHEMA,
    baseline_policy,
    load_trajectory,
    replay_trajectory,
    run_evaluation,
)

ROOMS = ("living", "bedroom")
MODES = ("off", "heat", "cool", "auto")


class _Room:
    def __init__(self, asleep: bool) -> None:
        self.asleep = asleep


class _State:
    def __init__(self, rooms: dict) -> None:
        self.rooms = rooms


class FakeSimulator:
    def __init__(self) -> None:
        self.rng = random.Random(0)
        self.step_index = 0
        self.rooms: dict = {}

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.step_index = 0
        self.rooms = {
            room: {
                "occupied": room == "bedroom",
                "indoorTempC": 18.0 + self.rng.random(),
                "lightOn": False,
                "hvac": {"mode": "off", "targetC": None, "running": False},
            }
            for room in ROOMS
        }

    def apply(self, action) -> float:
        energy = 0.0
        for i, room in enumerate(ROOMS):
            light, mode, setpoint = (int(v) for v in action[3 * i : 3 * i + 3])
            state = self.rooms[room]
            state["lightOn"] = bool(light)
            target = 16.0 + 0.5 * setpoint
            running = mode == 1 and state["indoorTempC"] < target
            state["hvac"] = {
                "mode": MODES[mode],
                "targetC": target if mode else None,
                "running": running,
            }
            drift = -0.3 + 0.1 * self.rng.random()  # weather noise from seed
            state["indoorTempC"] += drift + (0.8 if running else 0.0)
            state["occupied"] = (self.step_index + i) % 3 != 0
            energy += (0.5 if running else 0.0) + (0.02 if light else 0.0)
        self.step_index += 1
        return energy

    def get_house_state_v1(self) -> dict:
        # Returns the live dict on purpose: the runner must deep-copy it.
        return {
            "schemaVersion": "house-state-v1",
            "simulation": {"step": self.step_index, "timeStepMinutes": 15},
            "electricity": {"pricePerKwh": 0.19, "currency": "CAD"},
            "rooms": self.rooms,
        }

    def get_state(self) -> _State:
        return _State({r: _Room(self.step_index % 8 < 2) for r in ROOMS})


class FakeEnv:
    def __init__(self, horizon: int = 12, fail_at: int | None = None) -> None:
        self.simulator = FakeSimulator()
        self.horizon = horizon
        self.fail_at = fail_at

    def reset(self, seed=None):
        self.simulator.reset(seed)
        return [0.0] * 4, {}

    def step(self, action):
        if self.fail_at is not None and self.simulator.step_index == self.fail_at:
            raise RuntimeError("simulator exploded")
        energy = self.simulator.apply(action)
        info = {
            "energy_kwh": energy,
            "variable_electricity_cost_cad": energy * 0.19,
            "interval_duration_hours": 0.25,
            "reward_components": {"energy_cost": -energy * 0.19},
        }
        done = self.simulator.step_index >= self.horizon
        return [float(self.simulator.step_index)] * 4, -energy, False, done, info


class CyclingBaseline:
    """Deterministic stand-in for RuleBasedBaseline.predict."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, observation, deterministic=True):
        self.calls += 1
        heat = self.calls % 2
        return [1, heat, 8, self.calls % 2, 1, 6], None


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, env=None, **kwargs):
        return run_evaluation(
            env or FakeEnv(),
            baseline_policy(CyclingBaseline()),
            policy_version="test-baseline",
            scenario="working_weekday",
            seed=42,
            max_steps=50,
            output_dir=self.out,
            **kwargs,
        )

    def test_files_written_with_every_step(self) -> None:
        result = self._run()
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.stop_reason, "truncated")
        data = load_trajectory(result.trajectory_path)
        self.assertEqual(data["schemaVersion"], TRAJECTORY_SCHEMA)
        self.assertEqual(len(data["steps"]), 12)
        first = data["steps"][0]
        for key in (
            "houseState", "rawAction", "decision", "nextHouseState",
            "occupancy", "simulatorInfo", "scorecardRecord",
        ):
            self.assertIn(key, first)
        self.assertEqual(
            first["decision"]["requestedState"]["living"]["targetC"], 20.0
        )
        summary = json.loads(Path(result.summary_path).read_text())
        self.assertEqual(summary["run_id"], result.run_id)
        self.assertEqual(summary["steps_recorded"], 12)
        self.assertEqual(summary["time_step_minutes"], 15.0)

    def test_states_are_copies_not_live_references(self) -> None:
        data = load_trajectory(self._run().trajectory_path)
        temps = [
            s["nextHouseState"]["rooms"]["living"]["indoorTempC"]
            for s in data["steps"]
        ]
        self.assertGreater(len(set(temps)), 1)
        self.assertEqual(
            data["steps"][1]["houseState"], data["steps"][0]["nextHouseState"]
        )

    def test_saved_trajectory_replays_exactly(self) -> None:
        result = self._run()
        check = replay_trajectory(FakeEnv(), result.trajectory_path)
        self.assertTrue(check["replayable"], check["mismatches"])
        self.assertEqual(check["steps_checked"], 12)

    def test_replay_detects_tampered_action(self) -> None:
        data = load_trajectory(self._run().trajectory_path)
        data["steps"][3]["rawAction"]["value"][1] = 2  # living mode -> cool
        check = replay_trajectory(FakeEnv(), data)
        self.assertFalse(check["replayable"])
        self.assertTrue(check["mismatches"][0].startswith("step[3]"))

    def test_replay_detects_different_simulator(self) -> None:
        result = self._run()
        data = load_trajectory(result.trajectory_path)
        data["seed"] = 7
        self.assertFalse(replay_trajectory(FakeEnv(), data)["replayable"])

    def test_failed_run_saves_partial_trajectory(self) -> None:
        with self.assertRaises(RuntimeError):
            self._run(env=FakeEnv(fail_at=5), run_id="failing-run")
        summary = json.loads((self.out / "failing-run_summary.json").read_text())
        self.assertEqual(summary["status"], "failed")
        self.assertIn("simulator exploded", summary["error"])
        data = load_trajectory(self.out / "failing-run_trajectory.json")
        self.assertEqual(len(data["steps"]), 5)
        partial = replay_trajectory(FakeEnv(), data)
        self.assertTrue(partial["replayable"], partial["mismatches"])


if __name__ == "__main__":
    unittest.main()