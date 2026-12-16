from copy import deepcopy
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.callbacks import CheckpointCallback

from rl_agent.train import TrainingBlockedError
from rl_agent.train.callbacks import EpisodeMetricsCallback
from rl_agent.train.cli import main
from rl_agent.train.offline_environment import create_environment
from rl_agent.train.pipeline import PPOTrainingPipeline
from rl_agent.train.ppo_config import PPOConfig_from_mapping, load_ppo_config
from rl_agent.train.mlflow_tracking import MLflowRun
from rl_agent.env.smart_home_env import SmartHomeEnv


class TinyMultiDiscreteEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(23,),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete([2, 4, 25, 2, 4, 25])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: object | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        return np.zeros(23, dtype=np.float32), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        del action
        return (
            np.zeros(23, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def _config_mapping(*, approved: bool, total_timesteps: int | None) -> dict[str, Any]:
    return {
        "ppo": {
            "learning_rate": 0.0003,
            "n_steps": 64,
            "batch_size": 40,
            "n_envs": 5,
            "n_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "use_sde": False,
            "sde_sample_freq": 1,
            "normalize_advantage": True,
            "target_kl": None,
            "seed": 42,
            "device": "cpu",
            "verbose": 0,
            "action_nvec": [2, 4, 25, 2, 4, 25],
            "total_timesteps": total_timesteps,
        },
        "checkpoint": {
            "save_frequency": 64,
            "save_path": "reports/checkpoints",
            "name_prefix": "rl_model",
        },
        "mlflow": {
            "tracking_uri": "sqlite:///./reports/mlflow.db",
            "experiment_name": "test-cli",
            "run_name": None,
        },
        "training_gate": {
            "allow_training": approved,
            "observation_approved": approved,
            "reward_approved": approved,
            "authoritative_simulator_approved": approved,
            "public_command_contract_approved": False,
            "episode_protocol_approved": approved,
        },
    }


def _write_config(
    path: Path,
    *,
    approved: bool,
    total_timesteps: int | None,
) -> None:
    import yaml

    path.write_text(
        yaml.safe_dump(
            _config_mapping(
                approved=approved,
                total_timesteps=total_timesteps,
            ),
            sort_keys=False,
        ),
        encoding="utf-8",
    )


class _FakeMLflowRun:
    instances: list["_FakeMLflowRun"] = []

    def __init__(self, config: Any) -> None:
        self.config = config
        self.params: dict[str, Any] = {}
        self.stop_reasons: list[str] = []
        self.__class__.instances.append(self)

    def __enter__(self) -> "_FakeMLflowRun":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        del exc_type, exc_value, traceback
        return False

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)

    def log_stop_reason(self, stop_reason: str) -> None:
        self.stop_reasons.append(stop_reason)

    def log_artifact(self, file_path: str | Path) -> None:
        self.params["final_model"] = Path(file_path)

    def log_artifacts(self, directory: str | Path) -> None:
        self.params["checkpoint_directory"] = Path(directory)


def test_cli_runs_only_an_explicit_approved_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "ppo.yaml"
    final_model = tmp_path / "final_model"
    _write_config(
        config_path,
        approved=True,
        total_timesteps=None,
    )
    captured: dict[str, Any] = {}

    monkeypatch.setattr("rl_agent.train.cli.MLflowRun", _FakeMLflowRun)

    def fake_train(
        self: PPOTrainingPipeline,
        *,
        callbacks: list[Any] | None = None,
    ) -> object:
        captured["callbacks"] = callbacks
        captured["total_timesteps"] = self.config.total_timesteps
        captured["environment"] = self.env
        return type("TrainedModel", (), {"num_timesteps": 3000})()

    def fake_save_model(
        self: PPOTrainingPipeline,
        path: str | Path,
    ) -> Path:
        del self
        captured["final_model"] = Path(path)
        return Path(path).with_suffix(".zip")

    monkeypatch.setattr(PPOTrainingPipeline, "train", fake_train)
    monkeypatch.setattr(PPOTrainingPipeline, "save_model", fake_save_model)

    result = main(
        [
            "--config",
            str(config_path),
            "--env-factory",
            "rl_agent.train.offline_environment:create_environment",
            "--total-timesteps",
            "3000",
            "--final-model",
            str(final_model),
            "--run-name",
            "smoke-test",
        ]
    )

    assert result == 0
    assert captured["total_timesteps"] == 3000
    assert captured["final_model"] == final_model
    assert captured["environment"].num_envs == 5
    assert isinstance(captured["environment"].envs[0].env, SmartHomeEnv)
    callbacks = captured["callbacks"]
    assert len(callbacks) == 2
    assert isinstance(callbacks[0], CheckpointCallback)
    assert isinstance(callbacks[1], EpisodeMetricsCallback)
    assert _FakeMLflowRun.instances[-1].config.mlflow.run_name == "smoke-test"
    assert _FakeMLflowRun.instances[-1].params["ppo.total_timesteps"] == 3000
    assert _FakeMLflowRun.instances[-1].params["ppo.n_envs"] == 5
    assert _FakeMLflowRun.instances[-1].params["final_model"] == (
        final_model.with_suffix(".zip")
    )
    assert _FakeMLflowRun.instances[-1].stop_reasons == ["max_steps_reached"]


def test_cli_does_not_log_stop_reason_before_timestep_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "ppo.yaml"
    _write_config(config_path, approved=True, total_timesteps=3000)
    monkeypatch.setattr("rl_agent.train.cli.MLflowRun", _FakeMLflowRun)
    monkeypatch.setattr(
        PPOTrainingPipeline,
        "train",
        lambda self, *, callbacks=None: type(
            "TrainedModel", (), {"num_timesteps": 2048}
        )(),
    )
    monkeypatch.setattr(
        PPOTrainingPipeline,
        "save_model",
        lambda self, path: Path(path).with_suffix(".zip"),
    )

    result = main(
        [
            "--config",
            str(config_path),
            "--env-factory",
            "rl_agent.train.offline_environment:create_environment",
            "--final-model",
            str(tmp_path / "final_model"),
        ]
    )

    assert result == 0
    assert _FakeMLflowRun.instances[-1].stop_reasons == []


def test_cli_blocks_unapproved_configuration_before_loading_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "ppo.yaml"
    _write_config(
        config_path,
        approved=False,
        total_timesteps=3000,
    )

    def unexpected_factory(module_name: str, attribute_name: str) -> Any:
        del module_name, attribute_name
        raise AssertionError("Factory must not load for an unapproved run")

    monkeypatch.setattr(
        "rl_agent.train.cli._load_environment_factory",
        unexpected_factory,
    )

    with pytest.raises(TrainingBlockedError, match="unresolved approvals"):
        main(
            [
                "--config",
                str(config_path),
                "--env-factory",
                "approved_env:create_environment",
                "--final-model",
                str(tmp_path / "final_model"),
            ]
        )


def test_cli_blocks_missing_finite_timestep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "ppo.yaml"
    _write_config(
        config_path,
        approved=True,
        total_timesteps=None,
    )

    def unexpected_factory(module_name: str, attribute_name: str) -> Any:
        del module_name, attribute_name
        raise AssertionError("Factory must not load without finite timesteps")

    monkeypatch.setattr(
        "rl_agent.train.cli._load_environment_factory",
        unexpected_factory,
    )

    with pytest.raises(TrainingBlockedError, match="total_timesteps"):
        main(
            [
                "--config",
                str(config_path),
                "--env-factory",
                "approved_env:create_environment",
                "--final-model",
                str(tmp_path / "final_model"),
            ]
        )


def test_cli_reports_documented_install_when_simulator_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "ppo.yaml"
    _write_config(
        config_path,
        approved=True,
        total_timesteps=3000,
    )

    def missing_simulator(name: str) -> Any:
        if name == "Backend.simulator":
            raise ModuleNotFoundError(
                "No module named 'Backend.simulator'",
                name="Backend.simulator",
            )
        return import_module(name)

    monkeypatch.setattr(
        "rl_agent.train.cli.import_module",
        missing_simulator,
    )

    with pytest.raises(RuntimeError, match="requirements-dev.txt"):
        main(
            [
                "--config",
                str(config_path),
                "--env-factory",
                "rl_agent.train.offline_environment:create_environment",
                "--final-model",
                str(tmp_path / "final_model"),
            ]
        )


def test_config_helpers_support_explicit_timestep_and_mlflow_params() -> None:
    config = PPOConfig_from_mapping(
        deepcopy(_config_mapping(approved=True, total_timesteps=None))
    )

    updated = config.with_total_timesteps(3000).with_mlflow_run_name(
        "smoke-test"
    )

    assert updated.total_timesteps == 3000
    assert updated.mlflow_params()["ppo.n_envs"] == 5
    assert updated.mlflow.run_name == "smoke-test"
    assert updated.mlflow_params()["ppo.total_timesteps"] == 3000


def test_mlflow_run_logs_frontend_metadata_and_stop_reason_before_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PPOConfig_from_mapping(
        deepcopy(_config_mapping(approved=True, total_timesteps=3000))
    )
    config = replace(
        config,
        mlflow=replace(
            config.mlflow,
            policy_version="configured-policy",
            scenario_id="configured-scenario",
        ),
    )
    logged_tags: list[dict[str, str]] = []
    events: list[str] = []
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.set_experiment", lambda name: None)
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.start_run", lambda **kwargs: object())
    monkeypatch.setattr(
        "rl_agent.train.mlflow_tracking.mlflow.set_tags",
        lambda tags: (logged_tags.append(dict(tags)), events.append("tags")),
    )
    monkeypatch.setattr(
        "rl_agent.train.mlflow_tracking.mlflow.set_tag",
        lambda key, value: (logged_tags.append({key: value}), events.append(key)),
    )
    monkeypatch.setattr(
        "rl_agent.train.mlflow_tracking.mlflow.end_run",
        lambda status: events.append(f"end:{status}"),
    )

    with MLflowRun(config) as run:
        run.log_stop_reason("max_steps_reached")

    assert logged_tags == [
        {
            "runType": "training",
            "policyVersion": "configured-policy",
            "scenarioId": "configured-scenario",
        },
        {"stopReason": "max_steps_reached"},
    ]
    assert events.index("stopReason") < events.index("end:FINISHED")


def test_mlflow_run_omits_unconfigured_optional_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PPOConfig_from_mapping(
        deepcopy(_config_mapping(approved=True, total_timesteps=3000))
    )
    logged_tags: list[dict[str, str]] = []
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.set_experiment", lambda name: None)
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.start_run", lambda **kwargs: object())
    monkeypatch.setattr(
        "rl_agent.train.mlflow_tracking.mlflow.set_tags",
        lambda tags: logged_tags.append(dict(tags)),
    )
    monkeypatch.setattr("rl_agent.train.mlflow_tracking.mlflow.end_run", lambda status: None)

    with MLflowRun(config):
        pass

    assert logged_tags == [{"runType": "training"}]


def test_authoritative_offline_factory_returns_compatible_environment() -> None:
    environment = create_environment()
    observation, reset_info = environment.reset(seed=42)
    action = np.zeros(6, dtype=np.int64)
    next_observation, reward, terminated, truncated, info = environment.step(
        action
    )

    assert observation.shape == (23,)
    assert next_observation.shape == (23,)
    assert reset_info["seed"] == 42
    assert reward < 0.0
    assert terminated is False
    assert truncated is False
    assert info["reward_version"] == "reward-v1"
    assert info["reward_measurements"].interval_duration_hours == 1.0
    assert environment.config.step_duration_minutes == 60
    assert environment.config.max_episode_steps == 168
    assert environment.simulator.step_duration_minutes == 60
    assert environment.simulator.max_episode_steps == 168


def test_offline_training_configs_are_explicit_and_approved() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    smoke = load_ppo_config(project_dir / "configs" / "ppo_smoke.yaml")
    training = load_ppo_config(
        project_dir / "configs" / "ppo_training.yaml"
    )

    assert smoke.total_timesteps == 3000
    assert training.total_timesteps == 300000
    assert smoke.n_steps == 1000
    assert training.n_steps == 1000
    assert smoke.checkpoint.save_frequency == 1000
    assert training.checkpoint.save_frequency == 10000
    assert smoke.total_timesteps % smoke.n_steps == 0
    assert training.total_timesteps % training.n_steps == 0
    for config in (smoke, training):
        assert config.training_gate.allow_training is True
        assert config.training_gate.observation_approved is True
        assert config.training_gate.reward_approved is True
        assert (
            config.training_gate.authoritative_simulator_approved is True
        )
        assert config.training_gate.public_command_contract_approved is False
        assert config.training_gate.episode_protocol_approved is True
