from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "package_name",
    (
        "src",
        "src.schemas",
        "src.env",
        "src.decode",
        "src.baseline",
        "src.train",
        "src.eval",
        "src.release",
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
