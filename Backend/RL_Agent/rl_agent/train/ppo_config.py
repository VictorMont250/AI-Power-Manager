"""PPO configuration loading and validation."""

from dataclasses import dataclass, replace
from pathlib import Path
from numbers import Integral
from typing import Any, Mapping

import yaml

from rl_agent.decode.action_decoder import ACTION_NVECS


@dataclass(frozen=True)
class CheckpointConfig:
    save_frequency: int
    save_path: str
    name_prefix: str


@dataclass(frozen=True)
class MLflowConfig:
    tracking_uri: str
    experiment_name: str
    run_name: str | None
    policy_version: str | None
    scenario_id: str | None


@dataclass(frozen=True)
class TrainingGateConfig:
    allow_training: bool
    observation_approved: bool
    reward_approved: bool
    authoritative_simulator_approved: bool
    public_command_contract_approved: bool
    episode_protocol_approved: bool


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float
    n_steps: int
    batch_size: int
    n_envs: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    use_sde: bool
    sde_sample_freq: int
    normalize_advantage: bool
    target_kl: float | None
    seed: int | None
    device: str
    verbose: int
    total_timesteps: int | None
    checkpoint: CheckpointConfig
    mlflow: MLflowConfig
    training_gate: TrainingGateConfig
    action_nvec: tuple[int, ...] = ACTION_NVECS

    def with_total_timesteps(self, total_timesteps: int) -> "PPOConfig":
        """Return a copy with an explicitly configured finite horizon."""

        return replace(
            self,
            total_timesteps=_positive_int(
                total_timesteps,
                "ppo.total_timesteps",
            ),
        )

    def with_mlflow_run_name(self, run_name: str) -> "PPOConfig":
        """Return a copy with an explicit MLflow run name."""

        return replace(
            self,
            mlflow=replace(self.mlflow, run_name=run_name),
        )

    def mlflow_params(self) -> dict[str, Any]:
        """Return configuration values suitable for MLflow parameters."""

        params: dict[str, Any] = {
            "ppo.learning_rate": self.learning_rate,
            "ppo.n_steps": self.n_steps,
            "ppo.batch_size": self.batch_size,
            "ppo.n_envs": self.n_envs,
            "ppo.n_epochs": self.n_epochs,
            "ppo.gamma": self.gamma,
            "ppo.gae_lambda": self.gae_lambda,
            "ppo.clip_range": self.clip_range,
            "ppo.ent_coef": self.ent_coef,
            "ppo.vf_coef": self.vf_coef,
            "ppo.max_grad_norm": self.max_grad_norm,
            "ppo.use_sde": self.use_sde,
            "ppo.sde_sample_freq": self.sde_sample_freq,
            "ppo.normalize_advantage": self.normalize_advantage,
            "ppo.device": self.device,
            "ppo.verbose": self.verbose,
            "ppo.action_nvec": ",".join(str(value) for value in self.action_nvec),
            "checkpoint.save_frequency": self.checkpoint.save_frequency,
            "checkpoint.save_path": self.checkpoint.save_path,
            "checkpoint.name_prefix": self.checkpoint.name_prefix,
            "training_gate.allow_training": (
                self.training_gate.allow_training
            ),
            "training_gate.observation_approved": (
                self.training_gate.observation_approved
            ),
            "training_gate.reward_approved": (
                self.training_gate.reward_approved
            ),
            "training_gate.authoritative_simulator_approved": (
                self.training_gate.authoritative_simulator_approved
            ),
            "training_gate.public_command_contract_approved": (
                self.training_gate.public_command_contract_approved
            ),
            "training_gate.episode_protocol_approved": (
                self.training_gate.episode_protocol_approved
            ),
        }
        if self.total_timesteps is not None:
            params["ppo.total_timesteps"] = self.total_timesteps
        if self.seed is not None:
            params["ppo.seed"] = self.seed
        if self.target_kl is not None:
            params["ppo.target_kl"] = self.target_kl
        return params

    def ppo_kwargs(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "use_sde": self.use_sde,
            "sde_sample_freq": self.sde_sample_freq,
            "normalize_advantage": self.normalize_advantage,
            "target_kl": self.target_kl,
            "seed": self.seed,
            "device": self.device,
            "verbose": self.verbose,
        }


def _mapping(section: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = section.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Missing or invalid '{name}' configuration section")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be at least 1")
    return result


def _finite_float(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number")
    return result


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _optional_identifier(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string or null")
    return value.strip()


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def PPOConfig_from_mapping(data: Mapping[str, Any]) -> PPOConfig:
    ppo = _mapping(data, "ppo")
    checkpoint = _mapping(data, "checkpoint")
    mlflow = _mapping(data, "mlflow")
    gate = _mapping(data, "training_gate")

    learning_rate = _finite_float(ppo.get("learning_rate"), "ppo.learning_rate")
    gamma = _finite_float(ppo.get("gamma"), "ppo.gamma")
    gae_lambda = _finite_float(ppo.get("gae_lambda"), "ppo.gae_lambda")
    clip_range = _finite_float(ppo.get("clip_range"), "ppo.clip_range")
    ent_coef = _finite_float(ppo.get("ent_coef"), "ppo.ent_coef")
    vf_coef = _finite_float(ppo.get("vf_coef"), "ppo.vf_coef")
    max_grad_norm = _finite_float(
        ppo.get("max_grad_norm"), "ppo.max_grad_norm"
    )

    if not 0.0 < learning_rate:
        raise ValueError("ppo.learning_rate must be greater than 0")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("ppo.gamma must be between 0 and 1")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("ppo.gae_lambda must be between 0 and 1")
    if clip_range < 0.0:
        raise ValueError("ppo.clip_range must be non-negative")
    if ent_coef < 0.0 or vf_coef < 0.0 or max_grad_norm < 0.0:
        raise ValueError("ppo ent_coef, vf_coef, and max_grad_norm must be non-negative")

    target_kl_value = ppo.get("target_kl")
    target_kl: float | None
    if target_kl_value is None:
        target_kl = None
    else:
        target_kl = _finite_float(target_kl_value, "ppo.target_kl")
        if target_kl <= 0.0:
            raise ValueError("ppo.target_kl must be greater than 0")

    seed_value = ppo.get("seed")
    if seed_value is None:
        seed = None
    else:
        if isinstance(seed_value, bool) or not isinstance(seed_value, Integral):
            raise ValueError("ppo.seed must be an integer or null")
        seed = int(seed_value)
        if seed < 0:
            raise ValueError("ppo.seed must be non-negative")

    action_nvec_value = ppo.get("action_nvec")
    if action_nvec_value is None:
        action_nvec = ACTION_NVECS
    else:
        if not isinstance(action_nvec_value, (list, tuple)):
            raise ValueError("ppo.action_nvec must be a list")
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in action_nvec_value
        ):
            raise ValueError("ppo.action_nvec values must be integers")
        action_nvec = tuple(int(value) for value in action_nvec_value)
    if action_nvec != ACTION_NVECS:
        raise ValueError(
            f"ppo.action_nvec must match action-space-v1 {ACTION_NVECS}"
        )

    save_path = str(checkpoint.get("save_path", "")).strip()
    name_prefix = str(checkpoint.get("name_prefix", "")).strip()
    if not save_path:
        raise ValueError("checkpoint.save_path must not be empty")
    if not name_prefix:
        raise ValueError("checkpoint.name_prefix must not be empty")

    tracking_uri = str(mlflow.get("tracking_uri", "")).strip()
    experiment_name = str(mlflow.get("experiment_name", "")).strip()
    run_name_value = mlflow.get("run_name")
    run_name = None if run_name_value is None else str(run_name_value).strip()
    policy_version = _optional_identifier(
        mlflow.get("policy_version"), "mlflow.policy_version"
    )
    scenario_id = _optional_identifier(
        mlflow.get("scenario_id"), "mlflow.scenario_id"
    )
    if not tracking_uri:
        raise ValueError("mlflow.tracking_uri must not be empty")
    if not experiment_name:
        raise ValueError("mlflow.experiment_name must not be empty")

    return PPOConfig(
        learning_rate=learning_rate,
        n_steps=_positive_int(ppo.get("n_steps"), "ppo.n_steps"),
        batch_size=_positive_int(ppo.get("batch_size"), "ppo.batch_size"),
        n_envs=_positive_int(ppo.get("n_envs"), "ppo.n_envs"),
        n_epochs=_positive_int(ppo.get("n_epochs"), "ppo.n_epochs"),
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        use_sde=_boolean(ppo.get("use_sde"), "ppo.use_sde"),
        sde_sample_freq=_positive_int(
            ppo.get("sde_sample_freq"), "ppo.sde_sample_freq"
        ),
        normalize_advantage=_boolean(
            ppo.get("normalize_advantage"), "ppo.normalize_advantage"
        ),
        target_kl=target_kl,
        seed=seed,
        device=str(ppo.get("device", "auto")).strip() or "auto",
        verbose=_nonnegative_int(ppo.get("verbose"), "ppo.verbose"),
        total_timesteps=_optional_positive_int(
            ppo.get("total_timesteps"), "ppo.total_timesteps"
        ),
        checkpoint=CheckpointConfig(
            save_frequency=_positive_int(
                checkpoint.get("save_frequency"), "checkpoint.save_frequency"
            ),
            save_path=save_path,
            name_prefix=name_prefix,
        ),
        mlflow=MLflowConfig(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name or None,
            policy_version=policy_version,
            scenario_id=scenario_id,
        ),
        training_gate=TrainingGateConfig(
            allow_training=_boolean(
                gate.get("allow_training"), "training_gate.allow_training"
            ),
            observation_approved=_boolean(
                gate.get("observation_approved"),
                "training_gate.observation_approved",
            ),
            reward_approved=_boolean(
                gate.get("reward_approved"), "training_gate.reward_approved"
            ),
            authoritative_simulator_approved=_boolean(
                gate.get("authoritative_simulator_approved"),
                "training_gate.authoritative_simulator_approved",
            ),
            public_command_contract_approved=_boolean(
                gate.get("public_command_contract_approved"),
                "training_gate.public_command_contract_approved",
            ),
            episode_protocol_approved=_boolean(
                gate.get("episode_protocol_approved"),
                "training_gate.episode_protocol_approved",
            ),
        ),
        action_nvec=action_nvec,
    )


def load_ppo_config(
    config_path: str | Path | Mapping[str, Any] | None = None,
) -> PPOConfig:
    if isinstance(config_path, Mapping):
        return PPOConfig_from_mapping(config_path)

    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "ppo.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"PPO config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)
    if not isinstance(data, Mapping):
        raise ValueError("PPO config must be a YAML mapping")
    return PPOConfig_from_mapping(data)
