
import numpy as np
import pytest

from models.battery import BatteryModel
from models.motor import MotorModel
from models.engine import EngineModel

from environment.action_mapping import (
    map_relative_engine_request,
)

from simulation.power_allocation import allocate_power


def make_models(soc=0.70):
    battery = BatteryModel(initial_soc=soc)
    motor = MotorModel()
    engine = EngineModel()

    return battery, motor, engine


def map_action(action, demand, soc=0.70, dt=1.0):
    battery, motor, _ = make_models(soc)

    return map_relative_engine_request(
        action=action,
        demand_kw=demand,
        battery=battery,
        motor=motor,
        dt_s=dt,
    )


def test_zero_demand_engine_request_is_zero():
    assert map_action(-1.0, 0.0) == 0.0


def test_negative_demand_engine_request_is_zero():
    assert map_action(-1.0, -20.0) == 0.0


def test_neutral_action_tracks_wheel_demand():
    request = map_action(0.0, 20.0)

    assert request == pytest.approx(20.0)


def test_positive_action_requests_motor_assistance():
    request = map_action(0.5, 20.0)

    assert request == pytest.approx(10.0)


def test_full_assistance_requests_zero_engine_power():
    request = map_action(1.0, 20.0)

    assert request == pytest.approx(0.0)


def test_full_charging_action_respects_battery_limit():
    request = map_action(-1.0, 20.0, soc=0.70)

    expected_surplus = 15.0 / 0.70

    assert request == pytest.approx(
        20.0 + expected_surplus
    )


def test_full_charging_action_at_max_soc_has_no_surplus():
    request = map_action(-1.0, 20.0, soc=0.80)

    assert request == pytest.approx(20.0)


def test_action_is_clipped_to_valid_range():
    request_low = map_action(-2.0, 20.0)
    request_high = map_action(2.0, 20.0)

    assert request_low == pytest.approx(
        map_action(-1.0, 20.0)
    )

    assert request_high == pytest.approx(
        map_action(1.0, 20.0)
    )


def test_invalid_timestep_raises_error():
    battery, motor, _ = make_models()

    with pytest.raises(ValueError):
        map_relative_engine_request(
            action=0.0,
            demand_kw=20.0,
            battery=battery,
            motor=motor,
            dt_s=0.0,
        )


def test_battery_headroom_changes_charging_request():
    request_70 = map_action(-1.0, 20.0, soc=0.70)
    request_799 = map_action(-1.0, 20.0, soc=0.799)

    assert request_799 < request_70


def test_allocator_keeps_engine_off_at_standstill():
    battery, motor, engine = make_models()

    allocation = allocate_power(
        demand_kw=0.0,
        engine_request_kw=0.0,
        engine=engine,
        motor=motor,
        battery=battery,
        dt_s=1.0,
    )

    assert allocation["engine_kw"] == pytest.approx(0.0)
    assert allocation["motor_kw"] == pytest.approx(0.0)


def test_allocator_keeps_engine_off_during_braking():
    battery, motor, engine = make_models()

    allocation = allocate_power(
        demand_kw=-20.0,
        engine_request_kw=0.0,
        engine=engine,
        motor=motor,
        battery=battery,
        dt_s=1.0,
    )

    assert allocation["engine_kw"] == pytest.approx(0.0)

    assert allocation["power_error_kw"] == pytest.approx(
        0.0,
        abs=1e-8,
    )


def test_propulsion_power_balance():
    battery, motor, engine = make_models()

    allocation = allocate_power(
        demand_kw=25.0,
        engine_request_kw=25.0,
        engine=engine,
        motor=motor,
        battery=battery,
        dt_s=1.0,
    )

    assert allocation["unmet_propulsion_kw"] == pytest.approx(
        0.0,
        abs=1e-8,
    )

    assert allocation["power_error_kw"] == pytest.approx(
        0.0,
        abs=1e-8,
    )

