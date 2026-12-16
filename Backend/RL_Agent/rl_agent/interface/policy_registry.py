"""Reusable evaluation policies for backend inference and evaluation runs."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rl_agent.baseline.rule_based import RuleBasedBaseline
from rl_agent.env.observation_mapper import (
    ObservationMapper,
    identity_normalization_statistics,
)
from rl_agent.interface.agent import SmartHomeAgent

BASELINE_POLICY_VERSION = "rule-based-baseline-v1"
PREVIOUS_PPO_POLICY_VERSION = "ppo-training-001"
SECOND_PPO_POLICY_VERSION = "ppo-training-002"
PPO_POLICY_VERSION = "ppo-training-003"
PREVIOUS_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "reports" / "ppo_training.zip"
)
SECOND_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "reports" / "ppo_training_002.zip"
)
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "reports" / "ppo_training_003.zip"
)
PPO_RELEASES = (
    (
        PREVIOUS_PPO_POLICY_VERSION,
        PREVIOUS_MODEL_PATH,
        "PPO Training 001 (n_envs=1)",
        "Original PPO checkpoint trained with one environment.",
    ),
    (
        SECOND_PPO_POLICY_VERSION,
        SECOND_MODEL_PATH,
        "PPO Training 002 (n_envs=5)",
        "Second PPO training release, trained with five parallel environments.",
    ),
    (
        PPO_POLICY_VERSION,
        DEFAULT_MODEL_PATH,
        "PPO Training 003 (n_envs=5, batch_size=64)",
        "Third PPO training release with batch_size=64.",
    ),
)


class PolicyUnavailableError(RuntimeError):
    """Raised when a requested policy cannot be loaded for inference."""


class EvaluationPolicyRegistry:
    """Load and retain the baseline and versioned PPO policies."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        means, stds = identity_normalization_statistics()
        self.observation_mapper = ObservationMapper(
            normalization_means=means,
            normalization_stds=stds,
        )
        self.baseline = RuleBasedBaseline(
            normalization_means=means,
            normalization_stds=stds,
        )
        self.model_paths = {
            version: self.model_path if version == PPO_POLICY_VERSION else path
            for version, path, _label, _description in PPO_RELEASES
        }
        self.agents: dict[str, SmartHomeAgent] = {}
        self.ppo_errors: dict[str, str] = {}
        for version, path in self.model_paths.items():
            if not path.is_file():
                self.ppo_errors[version] = f"PPO model not found: {path}"
                continue
            try:
                self.agents[version] = SmartHomeAgent(
                    path,
                    self.observation_mapper,
                )
            except Exception as exc:
                self.ppo_errors[version] = f"{type(exc).__name__}: {exc}"

    def policies(self) -> list[dict[str, Any]]:
        policies = [
            {
                "policyVersion": BASELINE_POLICY_VERSION,
                "label": "Rule-based evaluation baseline",
                "description": (
                    "The deterministic RuleBasedBaseline used in the "
                    "evaluation comparison."
                ),
                "available": True,
            }
        ]
        for version, _path, label, description in PPO_RELEASES:
            policy: dict[str, Any] = {
                "policyVersion": version,
                "label": label,
                "description": (
                    f"{description} Checkpoint: "
                    f"{self.model_paths[version].name}."
                ),
                "available": version in self.agents,
            }
            if version in self.ppo_errors:
                policy["unavailableReason"] = self.ppo_errors[version]
            policies.append(policy)
        return policies

    def policy(
        self,
        policy_version: str,
    ) -> Callable[[Any, Mapping[str, Any]], Any]:
        if policy_version == BASELINE_POLICY_VERSION:
            def baseline_policy(
                observation: Any,
                house_state: Mapping[str, Any],
            ) -> Any:
                del house_state
                action, _state = self.baseline.predict(
                    observation,
                    deterministic=True,
                )
                return action

            return baseline_policy

        if policy_version in self.model_paths:
            agent = self.agents.get(policy_version)
            if agent is None:
                raise PolicyUnavailableError(
                    self.ppo_errors.get(
                        policy_version,
                        "PPO policy is unavailable",
                    )
                )

            def ppo_policy(
                observation: Any,
                house_state: Mapping[str, Any],
            ) -> Any:
                del observation
                return agent.predict(
                    house_state,
                    deterministic=True,
                )["rawAction"]

            return ppo_policy

        raise KeyError(f"unsupported policyVersion '{policy_version}'")
