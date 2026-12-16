from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
from mlflow.tracking import MlflowClient
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.callbacks import CheckpointCallback

from rl_agent.train import (
    MLflowRun,
    PPOTrainingPipeline,
    TrainingBlockedError,
    load_ppo_model,
    load_ppo_config,
)
from rl_agent.train.callbacks import EpisodeMetricsCallback, create_checkpoint_callback
from rl_agent.train.ppo_config import PPOConfig_from_mapping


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
        options=None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        return np.zeros(23, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(23, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def _config_mapping() -> dict[str, object]:
    return {
        "ppo": {
            "learning_rate": 0.0003,
            "n_steps": 64,
            "batch_size": 64,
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
            "total_timesteps": None,
        },
        "checkpoint": {
            "save_frequency": 64,
            "save_path": "reports/checkpoints",
            "name_prefix": "rl_model",
        },
        "mlflow": {
            "tracking_uri": "sqlite:///./reports/mlflow.db",
            "experiment_name": "test-smart-home-rl",
            "run_name": None,
        },
        "training_gate": {
            "allow_training": False,
            "observation_approved": False,
            "reward_approved": False,
            "authoritative_simulator_approved": False,
            "public_command_contract_approved": False,
            "episode_protocol_approved": False,
        },
    }


def test_load_default_ppo_config() -> None:
    config = load_ppo_config()

    assert config.action_nvec == (2, 4, 25, 2, 4, 25)
    assert config.n_envs == 5
    assert config.total_timesteps is None
    assert config.training_gate.allow_training is False
    assert config.checkpoint.save_frequency == 2048


def test_ppo_config_rejects_wrong_action_nvec() -> None:
    data = deepcopy(_config_mapping())
    data["ppo"]["action_nvec"] = [2, 4, 24, 2, 4, 25]

    with pytest.raises(ValueError, match="action-space-v1"):
        PPOConfig_from_mapping(data)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("n_steps", 0),
        ("batch_size", -1),
        ("n_envs", 0),
        ("n_epochs", 0),
        ("gamma", 1.5),
        ("clip_range", -0.1),
        ("verbose", -1),
    ),
)
def test_ppo_config_rejects_invalid_numeric_values(
    field: str,
    value: int | float,
) -> None:
    data = deepcopy(_config_mapping())
    data["ppo"][field] = value

    with pytest.raises(ValueError):
        PPOConfig_from_mapping(data)


def test_prepare_model_supports_action_space_v1(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    config = PPOConfig_from_mapping(data)
    env = TinyMultiDiscreteEnv()
    pipeline = PPOTrainingPipeline(env, config)

    model = pipeline.prepare_model()

    assert tuple(model.action_space.nvec) == (2, 4, 25, 2, 4, 25)
    assert model.policy is not None


def test_training_gate_rejects_unapproved_run(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = tmp_path.as_uri()
    data["ppo"]["total_timesteps"] = 64
    config = PPOConfig_from_mapping(data)
    pipeline = PPOTrainingPipeline(TinyMultiDiscreteEnv(), config)

    with pytest.raises(TrainingBlockedError, match="unresolved approvals"):
        pipeline.train()


def test_offline_training_does_not_require_public_command_gate(
    tmp_path: Path,
) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = tmp_path.as_uri()
    data["ppo"]["total_timesteps"] = 64
    data["training_gate"] = {
        "allow_training": True,
        "observation_approved": True,
        "reward_approved": True,
        "authoritative_simulator_approved": True,
        "public_command_contract_approved": False,
        "episode_protocol_approved": True,
    }
    config = PPOConfig_from_mapping(data)

    assert PPOTrainingPipeline(
        TinyMultiDiscreteEnv(),
        config,
    ).missing_training_approvals() == ()


def test_prepare_model_rejects_wrong_action_space(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = tmp_path.as_uri()
    config = PPOConfig_from_mapping(data)

    class WrongActionEnv(TinyMultiDiscreteEnv):
        def __init__(self) -> None:
            super().__init__()
            self.action_space = spaces.MultiDiscrete([2, 2])

    with pytest.raises(ValueError, match="action-space-v1"):
        PPOTrainingPipeline(WrongActionEnv(), config).prepare_model()


def test_checkpoint_callback_uses_config(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["checkpoint"]["save_path"] = str(tmp_path)
    data["checkpoint"]["name_prefix"] = "test_model"
    config = PPOConfig_from_mapping(data)

    callback = create_checkpoint_callback(config)

    assert isinstance(callback, CheckpointCallback)
    assert callback.save_freq == 64
    assert callback.save_path == str(tmp_path)
    assert callback.name_prefix == "test_model"


def test_save_and_load_ppo_model(tmp_path: Path) -> None:
    config = PPOConfig_from_mapping(_config_mapping())
    env = TinyMultiDiscreteEnv()
    pipeline = PPOTrainingPipeline(env, config)
    model = pipeline.prepare_model()
    destination = tmp_path / "checkpoint" / "model"

    saved_path = pipeline.save_model(destination)
    loaded = load_ppo_model(saved_path, env=env, device="cpu")

    assert saved_path.is_file()
    assert tuple(loaded.action_space.nvec) == (2, 4, 25, 2, 4, 25)


class _MetricsCollector:
    def __init__(self) -> None:
        self.values: list[tuple[dict[str, float], int | None]] = []

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        self.values.append((metrics, step))


def test_episode_metrics_callback_logs_completed_episode() -> None:
    collector = _MetricsCollector()
    callback = EpisodeMetricsCallback(collector)
    callback.num_timesteps = 64
    callback.locals = {
        "dones": [True],
        "infos": [{"episode": {"r": 12.5, "l": 25}}],
    }

    assert callback._on_step() is True
    assert collector.values == [
        ({"episode/reward": 12.5}, 64),
        ({"episode/length": 25.0}, 64),
    ]


def test_episode_metrics_callback_accepts_numpy_dones() -> None:
    collector = _MetricsCollector()
    callback = EpisodeMetricsCallback(collector)
    callback.num_timesteps = 64
    callback.locals = {
        "dones": np.array([True]),
        "infos": [{"episode": {"r": 12.5, "l": 25}}],
    }

    assert callback._on_step() is True
    assert collector.values == [
        ({"episode/reward": 12.5}, 64),
        ({"episode/length": 25.0}, 64),
    ]


def test_episode_metrics_callback_logs_actual_sb3_value_loss() -> None:
    collector = _MetricsCollector()

    class FakeSB3Logger:
        def __init__(self) -> None:
            self.records: list[tuple[str, object]] = []

        def record(self, key: str, value: object, **kwargs: object) -> None:
            del kwargs
            self.records.append((key, value))

    sb3_logger = FakeSB3Logger()
    callback = EpisodeMetricsCallback(collector)
    callback._model = SimpleNamespace(logger=sb3_logger)
    callback.num_timesteps = 128
    callback._on_training_start()

    sb3_logger.record("train/value_loss", 0.375)
    callback._on_training_end()

    assert sb3_logger.records == [("train/value_loss", 0.375)]
    assert collector.values == [({"train/value_loss": 0.375}, 128)]


def test_episode_metrics_callback_maps_authoritative_reward_components() -> None:
    collector = _MetricsCollector()
    callback = EpisodeMetricsCallback(collector)
    callback.num_timesteps = 41
    callback.locals = {
        "dones": [False],
        "infos": [
            {
                "reward_components": {
                    "discomfort_penalty": 1.25,
                    "lighting_penalty": 0.5,
                    "energy_cost": 0.08,
                    "equipment_switching_penalty": 2.0,
                }
            }
        ],
    }

    assert callback._on_step() is True
    assert collector.values == [
        (
            {
                "reward/comfort": 1.25,
                "reward/light": 0.5,
                "reward/cost": 0.08,
                "reward/cycling": 2.0,
            },
            41,
        )
    ]


def test_episode_metrics_callback_omits_unavailable_reward_components() -> None:
    collector = _MetricsCollector()
    callback = EpisodeMetricsCallback(collector)
    callback.num_timesteps = 42
    callback.locals = {
        "infos": [
            {"reward_components": {"discomfort_penalty": 1.0}},
        ],
    }

    assert callback._on_step() is True
    assert collector.values == [({"reward/comfort": 1.0}, 42)]


def test_mlflow_run_logs_params_metrics_and_artifacts(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    data["mlflow"]["experiment_name"] = "test-ppo-scaffolding"
    config = PPOConfig_from_mapping(data)
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    (artifact_directory / "manifest.txt").write_text(
        "pending approval",
        encoding="utf-8",
    )

    with MLflowRun(config) as run:
        run.log_params({"ppo_n_steps": 64, "seed": 42})
        run.log_metrics({"episode/reward": 1.0}, step=64)
        run.log_artifacts(artifact_directory)


def test_mlflow_run_logs_one_artifact_file(tmp_path: Path) -> None:
    data = deepcopy(_config_mapping())
    data["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    data["mlflow"]["experiment_name"] = "test-ppo-artifact-file"
    config = PPOConfig_from_mapping(data)
    artifact_file = tmp_path / "model.zip"
    artifact_file.write_bytes(b"model")

    run_id = ""
    with MLflowRun(config) as run:
        run_id = run.active_run.info.run_id
        run.log_artifact(artifact_file)

    client = MlflowClient(tracking_uri=config.mlflow.tracking_uri)
    artifact_paths = {
        artifact.path for artifact in client.list_artifacts(run_id)
    }
    assert "model.zip" in artifact_paths

