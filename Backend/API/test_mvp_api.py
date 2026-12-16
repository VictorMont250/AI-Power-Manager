"""Tests for the MVP contract layer (mvp_api.py).

Run from Backend/API:  python3 -m unittest test_mvp_api
Covers the MVP_REQUIREMENTS.md acceptance points owned by the data API:
house-state-v1 shape (section 3), batched inference correlation and
per-item error isolation (section 4), deterministic seeded demo states
(section 8), and command rejection without coercion (section 9.2).
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mvp_api as mvp


class TestHouseState(unittest.TestCase):
    def test_shape(self):
        s = mvp.build_house_state("routine", 7)
        self.assertEqual(s["schemaVersion"], "house-state-v1")
        self.assertEqual(s["simulation"]["step"], 7)
        self.assertEqual(s["simulation"]["timeStepMinutes"], 60)
        self.assertEqual(set(s["rooms"]), {"living", "bedroom"})
        for room in s["rooms"].values():
            for field in ("occupied", "indoorTempC", "lightOn", "hvac"):
                self.assertIn(field, room)
            for field in ("mode", "targetC", "running"):
                self.assertIn(field, room["hvac"])

    def test_deterministic(self):
        self.assertEqual(mvp.build_house_state("travel", 3),
                         mvp.build_house_state("travel", 3))

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            mvp.build_house_state("party", 7)


class TestBatchInference(unittest.TestCase):
    def _batch(self, requests):
        return mvp.run_batch({"schemaVersion": "inference-batch-v1",
                              "policyVersion": mvp.POLICY_VERSION,
                              "requests": requests})

    def test_correlation_and_error_isolation(self):
        good = mvp.build_house_state("routine", 7)
        code, res = self._batch([
            {"requestId": "a", "observation": good},
            {"requestId": "b", "observation": {"schemaVersion": "obs-v1"}},
            {"requestId": "a", "observation": good},
        ])
        self.assertEqual(code, 200)
        by_id = [(r["requestId"], r["status"]) for r in res["results"]]
        self.assertEqual(by_id, [("a", "ok"), ("b", "error"), ("a", "error")])
        self.assertEqual(res["results"][0]["decision"]["schemaVersion"],
                         "policy-decision-v1")

    def test_commands_only_describe_changes(self):
        state = mvp.build_house_state("routine", 7)
        decision = mvp.decide(state)
        for cmd in decision["commands"]:
            room = state["rooms"][cmd["room"]]
            if cmd["type"] == "set_light":
                self.assertNotEqual(cmd["on"], room["lightOn"])
            else:
                self.assertTrue(cmd["mode"] != room["hvac"]["mode"]
                                or cmd["targetC"] != room["hvac"]["targetC"])

    def test_unsupported_policy_version_fails_batch(self):
        code, _ = mvp.run_batch({"schemaVersion": "inference-batch-v1",
                                 "policyVersion": "ppo-unknown",
                                 "requests": []})
        self.assertEqual(code, 400)


class TestDemoStep(unittest.TestCase):
    def test_hvac_target_boundaries_and_half_degree_steps_are_accepted(self):
        commands = [
            {"type": "set_hvac", "room": "living", "mode": "heat",
             "targetC": target}
            for target in (16, 16.5, 28)
        ]
        commands.append({"type": "set_hvac", "room": "living", "mode": "off"})
        for command in commands:
            with self.subTest(command=command):
                code, response = mvp.demo_step({
                    "scenario": "routine",
                    "step": 7,
                    "decision": {"commands": [command]},
                })

                self.assertEqual(code, 200)
                self.assertEqual(response["validation"]["status"], "ok")

    def test_hvac_target_rules_are_enforced(self):
        commands = (
            {"type": "set_hvac", "room": "living", "mode": "heat"},
            {"type": "set_hvac", "room": "living", "mode": "off",
             "targetC": 20},
            {"type": "set_hvac", "room": "living", "mode": "heat",
             "targetC": 20.25},
            {"type": "set_hvac", "room": "living", "mode": "heat",
             "targetC": 28.5},
            {"type": "set_hvac", "room": "living", "mode": "heat",
             "targetC": 15.5},
        )
        for command in commands:
            with self.subTest(command=command):
                code, response = mvp.demo_step({
                    "scenario": "routine",
                    "step": 7,
                    "decision": {"commands": [command]},
                })

                self.assertEqual(code, 200)
                self.assertEqual(response["validation"]["status"], "rejected")
                self.assertIn("targetC", response["validation"]["errors"][0]["message"])

    def test_invalid_command_rejected_not_coerced(self):
        code, res = mvp.demo_step({
            "scenario": "routine", "step": 7,
            "decision": {"commands": [{"type": "set_hvac", "room": "kitchen",
                                       "mode": "heat", "targetC": 99}]}})
        self.assertEqual(code, 200)
        self.assertEqual(res["validation"]["status"], "rejected")
        # Nothing was applied: nextState is the current state (never null),
        # the outcome is the unmodified step's outcome, and the failing
        # command is identified.
        self.assertEqual(res["nextState"], res["state"])
        self.assertIsNotNone(res["outcome"])
        failed = res["validation"]["failedCommands"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["command"]["room"], "kitchen")
        self.assertIn("kitchen", failed[0]["message"])

    def test_seed_selects_the_day(self):
        code, res = mvp.demo_step({
            "scenario": "routine", "step": 7, "seed": 7,
            "decision": {"commands": []}})
        self.assertEqual(code, 200)
        self.assertTrue(res["state"]["simulation"]["timestamp"]
                        .startswith("2026-01-08"))  # seed 7 -> Jan 1 + 7d
        self.assertTrue(res["demo"])

    def test_valid_command_applied_by_simulator(self):
        state = mvp.build_house_state("routine", 7)
        decision = mvp.decide(state)
        code, res = mvp.demo_step({"scenario": "routine", "step": 7,
                                   "decision": decision})
        self.assertEqual(code, 200)
        self.assertEqual(res["validation"]["status"], "ok")
        self.assertIsNotNone(res["nextState"])


class TestDemoRun(unittest.TestCase):
    def test_from_and_count(self):
        code, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                                  "from": 5, "count": 3})
        self.assertEqual(code, 200)
        self.assertEqual(res["schemaVersion"], "demo-run-v1")
        self.assertEqual([s["step"] for s in res["steps"]], [5, 6, 7])
        self.assertEqual(res["startDate"], "2026-01-15")

    def test_steps_carry_outcome(self):
        code, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                                  "from": 0, "count": 4})
        self.assertEqual(code, 200)
        for s in res["steps"]:
            self.assertEqual(s["validation"]["status"], "ok")
            self.assertIn("energy", s["outcome"])
            self.assertIn("totalKwh", s["outcome"])
            self.assertIn("costIncrementCad", s["outcome"])
            self.assertIn("comfort", s["outcome"])
        step_sum = round(sum(s["outcome"]["totalKwh"] for s in res["steps"]), 4)
        self.assertEqual(step_sum, res["totals"]["totalKwh"])

    def test_run_is_deterministic_and_seed_changes_inputs(self):
        _, a = mvp.run_loop({"scenario": "routine", "seed": 42,
                             "from": 0, "count": 6})
        _, b = mvp.run_loop({"scenario": "routine", "seed": 42,
                             "from": 0, "count": 6})
        self.assertEqual(a, b)
        _, c = mvp.run_loop({"scenario": "routine", "seed": 7,
                             "from": 0, "count": 6})
        self.assertNotEqual(a["startDate"], c["startDate"])
        self.assertNotEqual(
            a["steps"][0]["state"]["simulation"]["outdoorTempC"],
            c["steps"][0]["state"]["simulation"]["outdoorTempC"])

    def test_run_spans_midnight(self):
        code, res = mvp.run_loop({"scenario": "home", "seed": 42,
                                  "from": 22, "count": 4})
        self.assertEqual(code, 200)
        stamps = [s["state"]["simulation"]["timestamp"]
                  for s in res["steps"]]
        self.assertTrue(stamps[0].startswith("2026-01-15T22"))
        self.assertTrue(stamps[-1].startswith("2026-01-16T01"))

    def test_total_steps_and_done(self):
        _, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                               "from": 0, "count": 24})
        self.assertEqual(res["totalSteps"], 168)
        self.assertFalse(res["done"])
        _, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                               "from": 144, "count": 24})
        self.assertTrue(res["done"])
        self.assertTrue(res["demo"])

    def test_start_date_selects_season(self):
        code, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                                  "from": 0, "count": 2,
                                  "startDate": "2026-07-01"})
        self.assertEqual(code, 200)
        self.assertEqual(res["startDate"], "2026-07-01")
        self.assertEqual(res["startDateSource"], "request")
        self.assertTrue(res["steps"][0]["state"]["simulation"]["timestamp"]
                        .startswith("2026-07-01"))
        # July in Halifax is warm; January (the seed default) is not.
        self.assertGreater(
            res["steps"][0]["state"]["simulation"]["outdoorTempC"], 10)
        code, _ = mvp.run_loop({"scenario": "routine",
                                "startDate": "July 1"})
        self.assertEqual(code, 400)

    def test_summary_covers_whole_run_and_fixed_charge(self):
        _, res = mvp.run_loop({"scenario": "routine", "seed": 42,
                               "from": 0, "count": 24})
        s = res["summary"]
        by_type = sum(s["energyByTypeKwh"].values())
        self.assertAlmostEqual(by_type, s["totalKwh"], places=3)
        self.assertEqual(set(s["energyByTypeKwh"]),
                         {"lightingKwh", "heatingKwh", "coolingKwh",
                          "baseKwh"})
        self.assertEqual(s["fixedMonthlyChargeCad"], 20.08)
        self.assertTrue(s["fixedChargeIncluded"])
        self.assertAlmostEqual(s["totalCostCad"],
                               s["energyCostCad"] + 20.08, places=4)
        self.assertEqual(s["stepsOk"] + s["stepsRejected"], 24)

    def test_away_steps_are_not_rejected(self):
        # Regression: the policy's away target (15 C) was below the
        # validator minimum (16 C), so every away step was rejected -
        # 23 of 24 in travel, 39 of 168 in routine.
        for scenario, count in (("travel", 24), ("routine", 168)):
            _, res = mvp.run_loop({"scenario": scenario, "seed": 42,
                                   "from": 0, "count": count})
            rejected = [s["step"] for s in res["steps"]
                        if s["validation"]["status"] == "rejected"]
            self.assertEqual(rejected, [], scenario)
            self.assertEqual(res["summary"]["stepsRejected"], 0)

    def test_midnight_chains_indoor_temperature(self):
        from datetime import date, timedelta
        import api as core
        d1 = date(2026, 1, 15)
        d2 = d1 + timedelta(days=1)
        day1 = mvp._frames("home", d=d1, temps=mvp.seeded_temps(42, d1))
        final = {zid: day1[23]["rooms"][zid]["indoorTempC"]
                 for zid in core.ROOM_IDS}
        chained = mvp._frames("home", d=d2,
                              temps=mvp.seeded_temps(42, d2),
                              initial_t_in=final)
        _, res = mvp.run_loop({"scenario": "home", "seed": 42,
                               "from": 0, "count": 48})
        run_temps = {zid: r["indoorTempC"] for zid, r
                     in res["steps"][24]["state"]["rooms"].items()}
        chained_temps = {zid: chained[0]["rooms"][zid]["indoorTempC"]
                         for zid in core.ROOM_IDS}
        self.assertEqual(run_temps, chained_temps)
        fresh = mvp._frames("home", d=d2, temps=mvp.seeded_temps(42, d2))
        fresh_temps = {zid: fresh[0]["rooms"][zid]["indoorTempC"]
                       for zid in core.ROOM_IDS}
        self.assertNotEqual(run_temps, fresh_temps)


class TestPoliciesAndRationale(unittest.TestCase):
    def test_policies_list(self):
        pols = mvp.policies()
        self.assertEqual([p["policyVersion"] for p in pols],
                         [mvp.POLICY_VERSION])
        self.assertTrue(all(p["label"] for p in pols))

    def test_decision_carries_rationale(self):
        decision = mvp.decide(mvp.build_house_state("routine", 7))
        self.assertIn("rationale", decision)
        self.assertTrue(decision["rationale"])

    def test_baseline_off_request_omits_target(self):
        state = mvp.build_house_state("routine", 7)
        living = state["rooms"]["living"]
        zone = next(zone for zone in mvp.core.ZONES if zone["id"] == "living")
        target = mvp.core.zone_setpoint(zone, 7)
        living["indoorTempC"] = target
        living["hvac"]["mode"] = "heat"
        living["hvac"]["running"] = False
        living["hvac"]["targetC"] = target

        decision = mvp.decide(state)
        requested = decision["requestedState"]["living"]
        command = next(
            command
            for command in decision["commands"]
            if command.get("type") == "set_hvac"
            and command.get("room") == "living"
        )

        self.assertEqual(requested["hvacMode"], "off")
        self.assertNotIn("targetC", requested)
        self.assertEqual(command["mode"], "off")
        self.assertNotIn("targetC", command)

    def test_state_seed_selects_the_day(self):
        s = mvp.build_house_state("routine", 7, seed=7)
        self.assertTrue(s["simulation"]["timestamp"]
                        .startswith("2026-01-08"))


class TestEvaluationTrajectory(unittest.TestCase):
    def setUp(self):
        self.run_id = "evaluation-run-001"
        self.steps = [{"step": index} for index in range(5)]
        self.trajectory = {
            "schemaVersion": "evaluation-trajectory-v1",
            "policyVersion": "ppo-test",
            "scenario": "working_weekday",
            "seed": 42,
            "scorecard": {"energy_kwh": 12.5},
            "steps": self.steps,
        }
        self.run = {
            "runId": self.run_id,
            "tags": {"runType": "evaluation"},
        }

    def test_returns_requested_trajectory_window(self):
        with (
            patch.object(mvp, "_mlflow_source", return_value={"available": True}),
            patch.object(mvp, "_read_runs", return_value=([self.run], "sqlite")),
            patch.object(
                mvp,
                "_trajectory_from_mlflow",
                return_value=self.trajectory,
            ),
        ):
            code, result = mvp.evaluation_trajectory(self.run_id, 1, 2)

        self.assertEqual(code, 200)
        self.assertEqual(result["fromStep"], 1)
        self.assertEqual(result["nextStep"], 3)
        self.assertEqual(result["totalSteps"], 5)
        self.assertFalse(result["done"])
        self.assertEqual(result["steps"], self.steps[1:3])
        self.assertEqual(result["policyVersion"], "ppo-test")

    def test_last_window_is_marked_done(self):
        with (
            patch.object(mvp, "_mlflow_source", return_value={"available": True}),
            patch.object(mvp, "_read_runs", return_value=([self.run], "sqlite")),
            patch.object(
                mvp,
                "_trajectory_from_mlflow",
                return_value=self.trajectory,
            ),
        ):
            code, result = mvp.evaluation_trajectory(self.run_id, 4, 24)

        self.assertEqual(code, 200)
        self.assertEqual(result["steps"], self.steps[4:])
        self.assertTrue(result["done"])

    def test_rejects_invalid_page_size(self):
        code, result = mvp.evaluation_trajectory(self.run_id, 0, 0)
        self.assertEqual(code, 400)
        self.assertIn("count", result["error"])

    def test_missing_trajectory_explains_that_the_run_must_be_repeated(self):
        with (
            patch.object(mvp, "_mlflow_source", return_value={"available": True}),
            patch.object(mvp, "_read_runs", return_value=([self.run], "sqlite")),
            patch.object(mvp, "_trajectory_from_mlflow", return_value=None),
        ):
            code, result = mvp.evaluation_trajectory(self.run_id)

        self.assertEqual(code, 404)
        self.assertIn("no archived evaluation trajectory", result["error"])
        self.assertIn("re-run", result["error"])

    def test_does_not_serve_training_runs_as_evaluations(self):
        training_run = {
            "runId": self.run_id,
            "tags": {"runType": "training"},
        }
        with (
            patch.object(mvp, "_mlflow_source", return_value={"available": True}),
            patch.object(mvp, "_read_runs", return_value=([training_run], "sqlite")),
            patch.object(mvp, "_trajectory_from_mlflow") as read_trajectory,
        ):
            code, result = mvp.evaluation_trajectory(self.run_id)

        self.assertEqual(code, 404)
        self.assertIn("not an evaluation run", result["error"])
        read_trajectory.assert_not_called()

    def test_legacy_evaluation_run_name_is_classified_as_evaluation(self):
        run = {"name": "evaluation-ppo-working_weekday", "tags": {}}
        self.assertEqual(mvp._run_type(run), "evaluation")


class TestPolicyDemo(unittest.TestCase):
    def test_unavailable_policy_returns_service_unavailable(self):
        from rl_agent.interface.policy_registry import PolicyUnavailableError

        registry = MagicMock()
        registry.policy.side_effect = PolicyUnavailableError("checkpoint missing")
        with patch.object(mvp, "_policy_registry", return_value=registry):
            code, response = mvp.policy_demo_run({
                "policyVersion": "ppo-training-002",
                "scenario": "working_weekday",
            })

        self.assertEqual(code, 503)
        self.assertEqual(response["error"], "checkpoint missing")

    def test_policy_demo_returns_requested_page(self):
        policy = MagicMock()
        registry = MagicMock()
        registry.policy.return_value = policy
        env = MagicMock()
        env.config.max_episode_steps = 5
        steps = [{"step": index} for index in range(5)]
        scorecard = MagicMock()
        scorecard.as_dict.return_value = {"energy_kwh": 12.5}
        result = SimpleNamespace(decision_trace=steps, scorecard=scorecard)

        with (
            patch.object(mvp, "_policy_registry", return_value=registry),
            patch(
                "evaluation.runner.run_evaluation",
                return_value=result,
            ) as run_evaluation,
            patch(
                "rl_agent.train.offline_environment.create_environment",
                return_value=env,
            ) as create_environment,
        ):
            code, response = mvp.policy_demo_run({
                "policyVersion": "rule-based-baseline-v1",
                "scenario": "weekend",
                "seed": 7,
                "from": 2,
                "count": 2,
                "startDate": "2026-02-01",
            })

        self.assertEqual(code, 200)
        self.assertEqual(response["schemaVersion"], "evaluation-trajectory-v1")
        self.assertEqual(response["steps"], steps[2:4])
        self.assertEqual(response["fromStep"], 2)
        self.assertEqual(response["nextStep"], 4)
        self.assertFalse(response["done"])
        self.assertEqual(response["scorecard"], {"energy_kwh": 12.5})
        create_environment.assert_called_once()
        self.assertEqual(create_environment.call_args.kwargs["profile"], "weekend")
        self.assertEqual(run_evaluation.call_args.kwargs["max_steps"], 5)
        env.close.assert_called_once()

    def test_policy_demo_rejects_unknown_scenario_before_loading_policy(self):
        with patch.object(mvp, "_policy_registry") as registry:
            code, response = mvp.policy_demo_run({
                "policyVersion": "rule-based-baseline-v1",
                "scenario": "unknown",
            })

        self.assertEqual(code, 404)
        self.assertIn("unknown policy-demo scenario", response["error"])
        registry.assert_not_called()


class TestMetricHistory(unittest.TestCase):
    def test_sqlite_history_downsamples_in_buckets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "mlflow.db"
            with sqlite3.connect(db_path) as connection:
                connection.execute("CREATE TABLE runs (run_uuid TEXT)")
                connection.execute(
                    """
                    CREATE TABLE metrics (
                        key TEXT,
                        value REAL,
                        step INTEGER,
                        timestamp INTEGER,
                        run_uuid TEXT
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO runs (run_uuid) VALUES (?)",
                    ("training-001",),
                )
                connection.executemany(
                    "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
                    [
                        ("train/value_loss", float(step), step, step * 1000, "training-001")
                        for step in range(10)
                    ],
                )

            with patch.object(mvp, "MLFLOW_DB_PATH", str(db_path)):
                history = mvp._history_via_sqlite("training-001", max_points=2)

        points = history["train/value_loss"]
        self.assertEqual(len(points), 2)
        self.assertEqual(
            [(point["step"], point["value"]) for point in points],
            [(4, 2.0), (9, 7.0)],
        )


if __name__ == "__main__":
    unittest.main()
