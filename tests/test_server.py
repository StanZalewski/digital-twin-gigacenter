from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data.drift import add_flow_drift
from data.faults import silence
from data.generate import FAN_SPEED, add_sensor_faults, server_temperature
from estimation.model_version import ModelVersion
from estimation.server import (
    calibrate_server,
    degrees_per_watt,
    heat_from_server,
    rescale_server,
)

HOUR = 360  # samples


@pytest.fixture
def model():
    return ModelVersion(
        rack_id=1, version=2, valid_from_s=0.0, heat_capacitance=200_000, air_mass_flow=1.4906,
        inlet_offset=0.0, server_offset=np.nan, server_resistance=np.nan, server_exponent=np.nan,
        thermometer_offset=0.0, uses_thermometer=True,
        uses_power_meter=True, fan_can_repeat=False,
        knows_cause=True, reason="test",
    )


@pytest.mark.parametrize(
    ("heat", "air_mass_flow", "expected"),
    [(15_000, 1.4906, 46.0), (7_500, 1.4906, 34.0), (15_000, 1.4906 / 4, 70.0)],
    ids=["full load", "half of the heat", "4 times less air"],
)
def test_server_temperature_matches_hand_calculation(heat, air_mass_flow, expected):
    # 24 degC above the inlet air of 22 degC, half the heat gives half of it, 4 times less air
    # gives twice as much
    truth = pd.DataFrame(
        {"temp_inlet": [22.0], "it_heat": [heat], "air_mass_flow": [air_mass_flow]}
    )

    assert server_temperature(truth)[0] == pytest.approx(expected)


def test_server_with_stopped_fans_has_a_finite_temperature():
    truth = pd.DataFrame({"temp_inlet": [22.0], "it_heat": [6000], "air_mass_flow": [0.0]})

    assert 40 < server_temperature(truth)[0] < 70


@pytest.mark.parametrize(
    ("air_mass_flow", "fan_speed"),
    [(1.4906 / 2, FAN_SPEED), (1.4906, FAN_SPEED / 2)],
    ids=["clogged filter", "slow fans"],
)
def test_less_air_makes_every_watt_warmer(air_mass_flow, fan_speed, model):
    rack = pd.DataFrame({"fan_speed_meas": [fan_speed]})
    model = replace(
        model, air_mass_flow=air_mass_flow, server_resistance=0.001, server_exponent=0.7
    )

    # Half of the air: 2 ** 0.7 = 1.62 times more
    assert degrees_per_watt(rack, model)[0] == pytest.approx(0.00162, rel=0.01)


def test_calibration_finds_the_offset_and_the_resistance(measurements, model):
    # Another server: 3 degC of constant error, 25 % more warming per watt than in the simulator
    inlet = measurements["temp_inlet_meas"]
    other = measurements.assign(
        temp_server_meas=inlet + 3 + 1.25 * (measurements["temp_server_meas"] - inlet)
    )

    fitted = calibrate_server(other, model)

    assert fitted.server_offset == pytest.approx(3, abs=0.2)
    assert fitted.server_resistance == pytest.approx(1.25 * 24 / 15_000, rel=0.01)


def test_fans_that_change_their_speed_show_the_exponent(controlled_truth, model):
    fitted = calibrate_server(add_sensor_faults(controlled_truth)[:8640], model)

    assert fitted.server_exponent == pytest.approx(0.5, abs=0.05)  # as in the simulator


def test_constant_fans_keep_the_typical_exponent(measurements, model):
    fitted = calibrate_server(measurements[:8640], model)

    assert fitted.server_exponent == pytest.approx(0.7, abs=0.05)


def test_heat_from_the_server_is_as_good_as_a_power_meter(truth, measurements, model):
    fitted = calibrate_server(measurements[:8640], model)

    heat = heat_from_server(measurements, fitted)

    error = (heat - truth["it_heat"])[8640:]
    assert error.rolling(HOUR).mean().abs().max() < 150  # W, 1 % of the day load
    assert error.std() < 450  # W, the noise of the power meter during the day


@pytest.mark.parametrize("sensor", ["temp_inlet_meas", "fan_speed_meas"])
def test_heat_is_known_between_two_readings_of_a_slow_sensor(sensor, measurements, model):
    fitted = calibrate_server(measurements[:8640], model)
    is_read = measurements["time_s"] % 60 == 0
    slow = measurements.assign(**{sensor: measurements[sensor].where(is_read)})

    assert heat_from_server(slow, fitted).notna().all()


def test_new_air_flow_needs_a_new_resistance(truth, model):
    fitted = calibrate_server(add_sensor_faults(truth)[:8640], model)
    # Far more than 10 %, so it is easy to see that the exponent is not exact
    clogged = add_flow_drift(truth).assign(air_mass_flow=0.4 * 1.4906)
    window = add_sensor_faults(clogged)[14 * HOUR : 15 * HOUR]
    window = window.assign(power_meter=window["it_heat_meas"])
    new = replace(fitted, air_mass_flow=0.4 * 1.4906)

    rescaled = rescale_server(window, new)

    assert heat_from_server(window, new).mean() < 13_000
    assert heat_from_server(window, rescaled).mean() == pytest.approx(15_000, rel=0.01)


@pytest.mark.parametrize("silent", ["temp_server_meas", "power_meter"])
def test_resistance_stays_when_a_sensor_is_silent(silent, measurements, model):
    fitted = calibrate_server(measurements[:8640], model)
    window = measurements.assign(power_meter=measurements["it_heat_meas"])[14 * HOUR : 15 * HOUR]

    assert rescale_server(window.assign(**{silent: np.nan}), fitted) == fitted


def test_inlet_offset_belongs_to_the_cold_server(measurements, model):
    shifted = measurements.assign(temp_inlet_meas=measurements["temp_inlet_meas"] + 0.7)

    fitted = calibrate_server(shifted, replace(model, inlet_offset=-0.7))

    assert fitted.server_offset == pytest.approx(0, abs=0.1)


def test_steady_load_does_not_give_a_wild_offset(truth, model):
    steady = add_sensor_faults(truth.assign(it_heat=15_000))

    fitted = calibrate_server(steady, model)

    assert abs(fitted.server_offset) < 1
    assert heat_from_server(steady, fitted).mean() == pytest.approx(15_000, rel=0.01)


def test_short_stop_of_the_fans_does_not_spoil_the_calibration(controlled_truth, model):
    # The PI controller starts with 4 min without air flow
    fitted = calibrate_server(add_sensor_faults(controlled_truth)[:8640], model)
    late = add_sensor_faults(controlled_truth)[14 * HOUR : 19 * HOUR]

    assert heat_from_server(late, fitted).mean() == pytest.approx(15_000, rel=0.02)


def test_fans_that_stand_still_do_not_spoil_the_calibration(truth, model):
    is_stopped = truth["time_s"].between(3 * 3600, 3.5 * 3600)
    stopped = truth.assign(
        air_mass_flow=truth["air_mass_flow"].mask(is_stopped, 0.0),
        fan_speed=truth["fan_speed"].mask(is_stopped, 0.0),
    )

    fitted = calibrate_server(add_sensor_faults(stopped)[:8640], model)

    assert fitted.server_resistance == pytest.approx(24 / 15_000, rel=0.03)
    assert 0.4 < fitted.server_exponent < 0.8


def test_rack_without_a_server_thermometer_has_no_second_power_meter(measurements, model):
    without = silence(measurements, "temp_server_meas", 0, 48)

    fitted = calibrate_server(without, model)

    assert fitted == model or np.isnan(fitted.server_resistance)
    assert heat_from_server(without, fitted).isna().all()


def test_heat_is_never_negative(measurements, model):
    fitted = replace(model, server_offset=30.0, server_resistance=0.0016, server_exponent=0.7)

    assert (heat_from_server(measurements, fitted) >= 0).all()
