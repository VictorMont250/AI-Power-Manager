"""MLflow experiment tracking scaffolding."""

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any

import mlflow

from rl_agent.train.ppo_config import PPOConfig


class MLflowRun:
    """Own one MLflow run and provide explicit parameter/metric/artifact logging."""

    def __init__(self, config: PPOConfig) -> None:
        self.config = config
        self.active_run: Any | None = None

    def __enter__(self) -> "MLflowRun":
        mlflow.set_tracking_uri(self.config.mlflow.tracking_uri)
        mlflow.set_experiment(self.config.mlflow.experiment_name)
        self.active_run = mlflow.start_run(run_name=self.config.mlflow.run_name)
        tags = {"runType": "training"}
        if self.config.mlflow.policy_version is not None:
            tags["policyVersion"] = self.config.mlflow.policy_version
        if self.config.mlflow.scenario_id is not None:
            tags["scenarioId"] = self.config.mlflow.scenario_id
        mlflow.set_tags(tags)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        status = "FAILED" if exc_type is not None else "FINISHED"
        mlflow.end_run(status=status)
        self.active_run = None
        return False

    def log_params(self, params: Mapping[str, Any]) -> None:
        mlflow.log_params(dict(params))

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        mlflow.log_metrics(dict(metrics), step=step)

    def log_stop_reason(self, stop_reason: str) -> None:
        """Log a known run stop reason before the active run is finalized."""

        if not stop_reason.strip():
            raise ValueError("stop_reason must not be empty")
        mlflow.set_tag("stopReason", stop_reason)

    def log_artifacts(self, directory: str | Path) -> None:
        artifact_directory = Path(directory)
        if not artifact_directory.is_dir():
            raise FileNotFoundError(
                f"Artifact directory not found: {artifact_directory}"
            )
        mlflow.log_artifacts(str(artifact_directory))

    def log_artifact(self, file_path: str | Path) -> None:
        """Log one local file as an MLflow artifact."""

        artifact_file = Path(file_path)
        if not artifact_file.is_file():
            raise FileNotFoundError(
                f"Artifact file not found: {artifact_file}"
            )
        mlflow.log_artifact(str(artifact_file))

