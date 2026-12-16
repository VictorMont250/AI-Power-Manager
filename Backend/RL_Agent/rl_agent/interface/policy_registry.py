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
PPO_POLICY_VERSION = "ppo-training-002"
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "reports" / "ppo_training_002.zip"
)


class PolicyUnavailableError(RuntimeError):
    """Raised when a requested policy cannot be loaded for inference."""


class EvaluationPolicyRegistry:
    """Load and retain the same baseline/PPO policies used by evaluation."""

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
        self.agent: SmartHomeAgent | None = None
        self.ppo_error: str | None = None
        if not self.model_path.is_file():
            self.ppo_error = f"PPO model not found: {self.model_path}"
        else:
            try:
                self.agent = SmartHomeAgent(
                    self.model_path,
                    self.observation_mapper,
                )
            except Exception as exc:
                self.ppo_error = f"{type(exc).__name__}: {exc}"

    def policies(self) -> list[dict[str, Any]]:
        ppo: dict[str, Any] = {
            "policyVersion": PPO_POLICY_VERSION,
            "label": "PPO Training 002 (n_envs=5)",
            "description": (
                "Second PPO training release, trained with five parallel "
                "environments and evaluated by evaluation/runner.py "
                f"({self.model_path.name})."
            ),
            "available": self.agent is not None,
        }
        if self.ppo_error:
            ppo["unavailableReason"] = self.ppo_error
        return [
            {
                "policyVersion": BASELINE_POLICY_VERSION,
                "label": "Rule-based evaluation baseline",
                "description": (
                    "The deterministic RuleBasedBaseline used in the "
                    "evaluation comparison."
                ),
                "available": True,
            },
            ppo,
        ]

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

        if policy_version == PPO_POLICY_VERSION:
            if self.agent is None:
                raise PolicyUnavailableError(
                    self.ppo_error or "PPO policy is unavailable"
                )
            agent = self.agent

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
