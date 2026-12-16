from importlib import import_module
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "package_name",
    (
        "rl_agent",
        "rl_agent.schemas",
        "rl_agent.env",
        "rl_agent.decode",
        "rl_agent.baseline",
        "rl_agent.train",
        "rl_agent.interface",
        "rl_agent.reward",
    ),
)
def test_source_packages_are_importable(package_name: str) -> None:
    package = import_module(package_name)

    assert package.__name__ == package_name
    assert package.__file__ is not None


def test_simulator_package_is_importable_from_rl_agent_project() -> None:
    package = import_module("Backend.simulator")

    assert package.__name__ == "Backend.simulator"
    assert package.__file__ is not None


def test_simulator_import_from_rl_agent_working_directory() -> None:
    rl_agent_directory = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from Backend.simulator import SmartHomeSimulator; "
            "print(SmartHomeSimulator.__module__)",
        ],
        cwd=rl_agent_directory,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Backend.simulator.simulator"
