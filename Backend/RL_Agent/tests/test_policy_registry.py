from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from rl_agent.interface import policy_registry
from rl_agent.interface.policy_registry import (
    BASELINE_POLICY_VERSION,
    PPO_POLICY_VERSION,
    PREVIOUS_PPO_POLICY_VERSION,
    EvaluationPolicyRegistry,
    PolicyUnavailableError,
)
from rl_agent.train.offline_environment import create_environment


def test_missing_checkpoint_is_reported_without_baseline_fallback(tmp_path) -> None:
    registry = EvaluationPolicyRegistry(tmp_path / "missing.zip")

    ppo = next(
        policy
        for policy in registry.policies()
        if policy["policyVersion"] == PPO_POLICY_VERSION
    )
    assert ppo["policyVersion"] == "ppo-training-002"
    assert ppo["label"] == "PPO Training 002 (n_envs=5)"
    assert ppo["available"] is False
    with pytest.raises(PolicyUnavailableError):
        registry.policy(PPO_POLICY_VERSION)

    assert registry.policies()[0]["policyVersion"] == BASELINE_POLICY_VERSION
    assert registry.policy(BASELINE_POLICY_VERSION)


def test_previous_training_release_uses_its_own_checkpoint(tmp_path) -> None:
    agent = MagicMock()
    agent.predict.return_value = {"rawAction": [1]}
    with (
        patch.object(policy_registry.Path, "is_file", return_value=True),
        patch.object(policy_registry, "SmartHomeAgent", return_value=agent) as load_agent,
    ):
        registry = EvaluationPolicyRegistry(tmp_path / "ppo_training_002.zip")
        previous_policy = registry.policy(PREVIOUS_PPO_POLICY_VERSION)
        result = previous_policy(None, {"schemaVersion": "house-state-v1"})

    assert result == [1]
    assert load_agent.call_args_list[0].args[0] == policy_registry.PREVIOUS_MODEL_PATH
    agent.predict.assert_called_once_with(
        {"schemaVersion": "house-state-v1"},
        deterministic=True,
    )


def test_baseline_policy_action_is_accepted_by_authoritative_environment(
) -> None:
    env = create_environment()
    try:
        observation, _info = env.reset(seed=42)
        house_state = env.simulator.get_house_state_v1()
        policy = EvaluationPolicyRegistry("missing.zip").policy(
            BASELINE_POLICY_VERSION
        )

        _observation, _reward, _terminated, _truncated, info = env.step(
            policy(observation, house_state)
        )

        assert info["translated_command"] is not None
    finally:
        env.close()


def test_environment_factory_uses_selected_profile_and_initial_timestamp() -> None:
    initial_timestamp = datetime(2026, 1, 17, 7, tzinfo=timezone.utc)
    env = create_environment(
        profile="weekend",
        initial_timestamp=initial_timestamp,
        time_zone="UTC",
    )
    try:
        env.reset(seed=42)
        state = env.simulator.get_house_state_v1()

        assert env.simulator.schedule.config.profile == "weekend"
        assert state["simulation"]["timestamp"] == initial_timestamp.isoformat()
        assert state["simulation"]["timeZone"] == "UTC"
    finally:
        env.close()
