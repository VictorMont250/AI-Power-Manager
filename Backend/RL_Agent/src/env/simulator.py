"""Initial boundary types for the authoritative simulator."""

from typing import Any, Mapping, Protocol


class AuthoritativeSimulator(Protocol):
    """Replaceable simulator interface used by SmartHomeEnv.

    The development mock implements this protocol structurally; it does not
    stand in for the shared authoritative simulator.
    """

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Any:
        ...

    def step(self, command: Any) -> Any:
        ...
