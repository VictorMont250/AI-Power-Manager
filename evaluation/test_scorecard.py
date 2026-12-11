"""Tests for evaluation/scorecard.py (scorecard-v1).

Expected values are hand-computed from the approved reward in
evaluation/README.md: weights discomfort 1.0, energy 0.3, lighting 0.5,
switching 0.1; normalization 2 degC*h, 1 CAD, 1 room-hour, 2 starts;
no clipping. Comfort bands: occupied 20-23, sleeping 17-20,
unoccupied/away minimum 15 degC.

Run with: python -m pytest evaluation/test_scorecard.py
(or plain: python evaluation/test_scorecard.py)
"""

from scorecard import aggregate_scorecards, compute_reward, compute_scorecard


def step(rooms, energy_kwh=0.0, price=0.20, **extra):
    record = {
        "rooms": rooms,
        "energy_kwh": energy_kwh,
        "electricity_price_cad_per_kwh": price,
    }
    record.update(extra)
    return record


def room(temp_c, occupancy, light_on=False, hvac_mode="off"):
    return {
        "temp_c": temp_c,
        "occupancy": occupancy,
        "light_on": light_on,
        "hvac_mode": hvac_mode,
    }


def test_perfect_step_only_energy_cost():
    # Occupied at 21 degC (in band), light on while occupied (no waste),
    # HVAC already heating on the first step (not a switching start).
    # 1 kWh at 0.20 CAD/kWh = 0.20 CAD. Reward = -(0.3 * 0.20 / 1) = -0.06.
    card = compute_scorecard(
        [step({"living": room(21.0, "occupied", True, "heat")}, energy_kwh=1.0)]
    )
    assert card.steps == 1
    assert card.energy_kwh == 1.0
    assert card.energy_cost_cad == 0.20
    assert card.discomfort_total_c_hours == 0.0
    assert card.lighting_waste_room_hours == 0.0
    assert card.hvac_switching_starts == 0
    assert card.total_reward == -0.06


def test_discomfort_below_and_above_by_occupancy():
    # Living occupied at 18 degC: 20 - 18 = 2 degC below for 1 h -> 2 degC*h.
    # Bedroom sleeping at 21 degC: 21 - 20 = 1 degC above for 1 h -> 1 degC*h.
    card = compute_scorecard(
        [
            step(
                {
                    "living": room(18.0, "occupied"),
                    "bedroom": room(21.0, "sleeping"),
                }
            )
        ]
    )
    assert card.discomfort_below_c_hours == 2.0
    assert card.discomfort_above_c_hours == 1.0
    assert card.discomfort_total_c_hours == 3.0


def test_unoccupied_floor_and_no_maximum():
    # Unoccupied at 14 degC is 1 degC below the approved 15 degC floor.
    # Unoccupied at 30 degC has no maximum, so no discomfort above.
    # "away" is an alias for "unoccupied".
    card = compute_scorecard(
        [
            step({"living": room(14.0, "unoccupied")}),
            step({"living": room(30.0, "away")}),
        ]
    )
    assert card.discomfort_below_c_hours == 1.0
    assert card.discomfort_above_c_hours == 0.0


def test_dt_hours_scales_discomfort_and_lighting():
    # Two half-hour steps, light on in an unoccupied room:
    # waste = 0.5 + 0.5 = 1.0 room-hour. Occupied room 2 degC below band
    # for 0.5 h each step: 2 * 0.5 + 2 * 0.5 = 2.0 degC*h.
    card = compute_scorecard(
        [
            step(
                {
                    "living": room(18.0, "occupied"),
                    "bedroom": room(18.0, "unoccupied", light_on=True),
                },
                dt_hours=0.5,
            ),
            step(
                {
                    "living": room(18.0, "occupied"),
                    "bedroom": room(18.0, "unoccupied", light_on=True),
                },
                dt_hours=0.5,
            ),
        ]
    )
    assert card.lighting_waste_room_hours == 1.0
    assert card.discomfort_below_c_hours == 2.0


def test_switching_starts_count_off_to_on_only():
    # off -> heat (start), heat -> cool (no), cool -> off (no),
    # off -> fan (start). Total 2 starts.
    modes = ["off", "heat", "cool", "off", "fan"]
    card = compute_scorecard(
        [step({"living": room(21.0, "occupied", hvac_mode=m)}) for m in modes]
    )
    assert card.hvac_switching_starts == 2


def test_reward_formula_hand_computed():
    # discomfort 2 degC*h -> 1.0 * 2/2 = 1.0
    # energy cost 1 CAD   -> 0.3 * 1/1 = 0.3
    # lighting 1 room-h   -> 0.5 * 1/1 = 0.5
    # switching 2 starts  -> 0.1 * 2/2 = 0.1
    # reward = -(1.0 + 0.3 + 0.5 + 0.1) = -1.9
    assert abs(compute_reward(2.0, 1.0, 1.0, 2) - (-1.9)) < 1e-9
    assert compute_reward(0.0, 0.0, 0.0, 0) == 0.0


def test_energy_cost_override_and_invalid_actions():
    # Recorded cost is used as-is when present (e.g. includes fixed charges
    # already allocated by the simulator). Invalid actions are counted but
    # are not a reward term.
    card = compute_scorecard(
        [
            step(
                {"living": room(21.0, "occupied")},
                energy_kwh=10.0,
                price=0.20,
                energy_cost_cad=2.50,
                invalid_action=True,
            ),
            step({"living": room(21.0, "occupied")}, invalid_action=True),
        ]
    )
    assert card.energy_cost_cad == 2.50
    assert card.invalid_actions == 2
    assert card.total_reward == -(0.3 * 2.50)


def test_aggregate_sums_and_reward_is_linear():
    first = compute_scorecard(
        [step({"living": room(18.0, "occupied")}, energy_kwh=1.0)]
    )
    second = compute_scorecard(
        [step({"living": room(21.0, "occupied")}, energy_kwh=2.0)]
    )
    total = aggregate_scorecards([first, second])
    assert total.steps == 2
    assert total.energy_kwh == 3.0
    assert total.discomfort_below_c_hours == 2.0
    # Reward is linear in its terms; allow float rounding (0.2 + 0.4 != 0.6).
    assert abs(total.total_reward - (first.total_reward + second.total_reward)) < 1e-9


def test_errors_are_raised_not_silently_scored():
    for bad in (
        [],
        [{"rooms": {"living": room(21.0, "occupied")}}],  # missing energy
        [step({"living": room(21.0, "partying")})],  # unknown occupancy
        [step({"living": room(21.0, "occupied", hvac_mode="blast")})],
        [step({"living": room(21.0, "occupied")}, dt_hours=0)],
    ):
        try:
            compute_scorecard(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All scorecard tests passed.")
