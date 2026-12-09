"""Tests for the MVP contract layer (mvp_api.py).

Run from Backend/API:  python3 -m unittest test_mvp_api
Covers the MVP_REQUIREMENTS.md acceptance points owned by the data API:
house-state-v1 shape (section 3), batched inference correlation and
per-item error isolation (section 4), deterministic seeded demo states
(section 8), and command rejection without coercion (section 9.2).
"""

import unittest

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
    def test_invalid_command_rejected_not_coerced(self):
        code, res = mvp.demo_step({
            "scenario": "routine", "step": 7,
            "decision": {"commands": [{"type": "set_hvac", "room": "kitchen",
                                       "mode": "heat", "targetC": 99}]}})
        self.assertEqual(code, 200)
        self.assertEqual(res["validation"]["status"], "rejected")
        self.assertIsNone(res["nextState"])

    def test_valid_command_applied_by_simulator(self):
        state = mvp.build_house_state("routine", 7)
        decision = mvp.decide(state)
        code, res = mvp.demo_step({"scenario": "routine", "step": 7,
                                   "decision": decision})
        self.assertEqual(code, 200)
        self.assertEqual(res["validation"]["status"], "ok")
        self.assertIsNotNone(res["nextState"])


if __name__ == "__main__":
    unittest.main()
