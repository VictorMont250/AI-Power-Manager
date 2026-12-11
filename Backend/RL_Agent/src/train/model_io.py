"""PPO model save/load interfaces."""

from pathlib import Path
from typing import Any

from stable_baselines3 import PPO


def save_ppo_model(model: PPO, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix == ".zip":
        destination = destination.with_suffix("")
    model.save(str(destination))
    saved = destination.with_suffix(".zip")
    if not saved.is_file():
        raise FileNotFoundError(f"PPO model was not saved at {saved}")
    return saved


def load_ppo_model(
    path: str | Path,
    *,
    env: Any | None = None,
    device: str = "auto",
    custom_objects: dict[str, Any] | None = None,
) -> PPO:
    model_path = Path(path)
    if model_path.suffix == ".zip":
        if not model_path.is_file():
            raise FileNotFoundError(f"PPO model not found: {model_path}")
        model_file = model_path
    else:
        model_file = Path(str(model_path) + ".zip")
        if not model_file.is_file():
            raise FileNotFoundError(f"PPO model not found: {model_file}")
    return PPO.load(
        str(model_file),
        env=env,
        device=device,
        custom_objects=custom_objects,
    )
