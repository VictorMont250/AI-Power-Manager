"""Initial boundary types for the authoritative simulator."""

from typing import Any, Mapping, Protocol


class AuthoritativeSimulator(Protocol):
    """Protocol implemented by the shared authoritative simulator adapter."""

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Any:
        ...

    def step(self, command: Any) -> Any:
        ...
