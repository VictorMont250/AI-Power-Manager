import numpy as np
import pytest

from rl_agent.decode.action_decoder import RawAction, decode_action


def _room(light_on: bool, mode: str, target_c: float | None) -> dict[str, object]:
    return {
        "lightOn": light_on,
        "hvac": {"mode": mode, "targetC": target_c, "running": False},
    }


def _state(
    living: dict[str, object] | None = None,
    bedroom: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "rooms": {
            "living": living or _room(False, "off", 20.0),
            "bedroom": bedroom or _room(False, "off", 20.0),
        }
    }


def test_decodes_controls_and_emits_only_changed_commands() -> None:
    raw_action = np.array([1, 1, 18, 0, 0, 24], dtype=np.int64)
    current_state = _state(
        living=_room(False, "heat", 20.0),
        bedroom=_room(True, "cool", 24.0),
    )

    decoded = decode_action(raw_action, current_state)

    assert decoded.raw_action == (1, 1, 18, 0, 0, 24)
    assert decoded.requested_state == {
        "living": {"lightOn": True, "hvacMode": "heat", "targetC": 25.0},
        "bedroom": {"lightOn": False, "hvacMode": "off"},
    }
    assert decoded.commands == [
        {"type": "set_light", "room": "living", "on": True},
        {
            "type": "set_hvac",
            "room": "living",
            "mode": "heat",
            "targetC": 25.0,
        },
        {"type": "set_light", "room": "bedroom", "on": False},
        {"type": "set_hvac", "room": "bedroom", "mode": "off"},
    ]


def test_decodes_bedroom_components_in_room_order() -> None:
    decoded = decode_action(
        [0, 0, 0, 1, 3, 1],
        _state(),
    )

    assert decoded.requested_state["bedroom"] == {
        "lightOn": True,
        "hvacMode": "auto",
        "targetC": 16.5,
    }


@pytest.mark.parametrize(
    ("mode_index", "expected_mode"),
    ((0, "off"), (1, "heat"), (2, "cool"), (3, "auto")),
)
def test_decodes_each_hvac_mode(mode_index: int, expected_mode: str) -> None:
    decoded = decode_action(
        [0, mode_index, 0, 0, 0, 0],
        _state(),
    )

    assert decoded.requested_state["living"]["hvacMode"] == expected_mode
    requested_room = decoded.requested_state["living"]
    if expected_mode == "off":
        assert "targetC" not in requested_room
    else:
        assert requested_room["targetC"] == 16.0


@pytest.mark.parametrize(
    ("setpoint_index", "expected_target"),
    ((0, 16.0), (1, 16.5), (24, 28.0)),
)
def test_decodes_setpoint_boundaries_and_increment(
    setpoint_index: int,
    expected_target: float,
) -> None:
    decoded = decode_action(
        [0, 1, setpoint_index, 0, 0, 0],
        _state(),
    )

    assert decoded.requested_state["living"]["targetC"] == expected_target


def test_off_mode_ignores_setpoint_and_emits_no_change_for_current_off_mode() -> None:
    current_state = _state()
    decoded_low = decode_action([0, 0, 0, 0, 0, 0], current_state)
    decoded_high = decode_action([0, 0, 24, 0, 0, 24], current_state)

    assert decoded_low.requested_state == decoded_high.requested_state
    assert "targetC" not in decoded_low.requested_state["living"]
    assert "targetC" not in decoded_high.requested_state["bedroom"]
    assert decoded_low.commands == []
    assert decoded_high.commands == []


def test_unchanged_active_controls_emit_no_commands() -> None:
    action = [1, 3, 24, 0, 1, 0]
    current_state = _state(
        living=_room(True, "auto", 28.0),
        bedroom=_room(False, "heat", 16.0),
    )

    decoded = decode_action(action, current_state)

    assert decoded.commands == []


@pytest.mark.parametrize(
    "invalid_action",
    (
        [0, 0, 0, 0, 0],
        [True, 0, 0, 0, 0, 0],
        [1.0, 0, 0, 0, 0, 0],
        [-1, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0],
        [0, 4, 0, 0, 0, 0],
        [0, 0, 25, 0, 0, 0],
        np.array([0, 0, 0, 0, 0, 0], dtype=np.float64),
        np.zeros((1, 6), dtype=np.int64),
        "000000",
    ),
)
def test_rejects_invalid_actions(invalid_action: RawAction) -> None:
    with pytest.raises(ValueError):
        decode_action(invalid_action, _state())


def test_rejects_active_current_hvac_without_finite_target() -> None:
    current_state = _state(living=_room(False, "heat", None))

    with pytest.raises(ValueError, match="targetC must be finite"):
        decode_action([0, 0, 0, 0, 0, 0], current_state)
