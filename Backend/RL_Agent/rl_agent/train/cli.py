"""Explicit command-line entry point for approved PPO training runs."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from stable_baselines3.common.env_util import make_vec_env

from rl_agent.train.mlflow_tracking import MLflowRun
from rl_agent.train.pipeline import PPOTrainingPipeline
from rl_agent.train.ppo_config import load_ppo_config


EnvironmentFactory = Callable[[], Any]


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        ) from exc
    if result < 1:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        )
    return result


def _environment_factory_spec(value: str) -> tuple[str, str]:
    module_name, separator, attribute_name = value.partition(":")
    if not separator or not module_name or not attribute_name:
        raise argparse.ArgumentTypeError(
            "environment factory must use MODULE:ATTRIBUTE"
        )
    return module_name, attribute_name


def _load_environment_factory(
    module_name: str,
    attribute_name: str,
) -> EnvironmentFactory:
    module = import_module(module_name)
    factory = getattr(module, attribute_name, None)
    if not callable(factory):
        raise ValueError(
            f"Environment factory {module_name}:{attribute_name} "
            "is missing or not callable"
        )
    return factory


def _require_simulator_package() -> None:
    """Fail explicitly when the documented editable install is missing."""

    try:
        import_module("Backend.simulator")
    except ModuleNotFoundError as exc:
        if exc.name not in ("Backend", "Backend.simulator"):
            raise
        raise RuntimeError(
            "Backend.simulator is not installed. From Backend/RL_Agent, "
            "run '..\\..\\.venv\\Scripts\\python.exe -m pip install "
            "-r requirements-dev.txt' using the repository-level .venv."
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an explicitly approved PPO training experiment.",
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="PPO YAML configuration with explicit training approvals.",
    )
    parser.add_argument(
        "--env-factory",
        required=True,
        type=_environment_factory_spec,
        help="Approved environment factory as MODULE:ATTRIBUTE.",
    )
    parser.add_argument(
        "--final-model",
        required=True,
        type=Path,
        help="Final PPO model destination; .zip is added when omitted.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=_positive_int,
        help="Explicit finite horizon override for this run.",
    )
    parser.add_argument(
        "--run-name",
        help="Optional MLflow run name override.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_ppo_config(args.config)
    if args.total_timesteps is not None:
        config = config.with_total_timesteps(args.total_timesteps)
    if args.run_name is not None:
        config = config.with_mlflow_run_name(args.run_name)

    guard_pipeline = PPOTrainingPipeline(None, config)
    guard_pipeline.validate_training_request()

    _require_simulator_package()
    module_name, attribute_name = args.env_factory
    environment_factory = _load_environment_factory(
        module_name,
        attribute_name,
    )
    environment = make_vec_env(
        environment_factory,
        n_envs=config.n_envs,
        seed=config.seed,
    )
    try:
        pipeline = PPOTrainingPipeline(environment, config)
        with MLflowRun(config) as run:
            run.log_params(config.mlflow_params())
            callbacks = pipeline.build_callbacks(metrics_logger=run)
            trained_model = pipeline.train(callbacks=callbacks)
            reached_timestep_target = (
                config.total_timesteps is not None
                and trained_model.num_timesteps >= config.total_timesteps
            )
            saved_path = pipeline.save_model(args.final_model)
            run.log_artifact(saved_path)
            checkpoint_directory = Path(config.checkpoint.save_path)
            if checkpoint_directory.is_dir():
                run.log_artifacts(checkpoint_directory)
            if reached_timestep_target:
                run.log_stop_reason("max_steps_reached")
    finally:
        environment.close()

    print(f"Saved PPO model to {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
