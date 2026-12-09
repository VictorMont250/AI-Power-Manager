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
