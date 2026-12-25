"""Every cause is checked on its own trace, without the filter and the alarm."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data.drift import add_flow_drift
from data.faults import freeze, shift, silence
from data.generate import add_sensor_faults, rerun_model
from estimation.diagnosis import explain_alarm
from estimation.model_version import ModelVersion

FAULT_START_H = 36
CAUSES = ["air flow changed", "inlet sensor is wrong", "power meter is wrong",
          "thermometer is wrong"]


@pytest.fixture
def healthy():
    """Parameters of the simulated rack, only the exponent is a guess (0.5 in the simulator)."""
    return ModelVersion(
        rack_id=1, version=2, valid_from_s=86_400.0, heat_capacitance=200_000,
        air_mass_flow=1.4906, inlet_offset=0.0, server_offset=0.0, server_resistance=24 / 15_000,
        server_exponent=0.7, thermometer_offset=0.0, uses_thermometer=True,
        uses_power_meter=True, fan_can_repeat=False,
        knows_cause=True, reason="calibrated",
    )


def broken_rack(cause: str, truth: pd.DataFrame, measurements: pd.DataFrame) -> pd.DataFrame:
    """Measurements of a rack in which one thing breaks at 36 h."""
    if cause == "air flow changed":
        return add_sensor_faults(add_flow_drift(truth))
    sensor, offset = {
        "inlet sensor is wrong": ("temp_inlet_meas", 1.0),
        "power meter is wrong": ("it_heat_meas", 1500.0),
        "thermometer is wrong": ("temp_return_meas", 1.0),
    }[cause]
    return shift(measurements, sensor, offset, FAULT_START_H)


def explain(
    measurements: pd.DataFrame, versions: list[ModelVersion], meter_scale: float = 1.0
) -> ModelVersion:
    """Explain the data from 36.2 to 36.7 h, one rack gets no warm air from other racks."""
    rack = measurements.assign(
        power_meter=measurements["it_heat_meas"], temp_inlet_calc=measurements["temp_supply_meas"]
    )
    window = rack[rack["time_s"].between(36.2 * 3600, 36.7 * 3600)]
    return explain_alarm(rack, window, 36.2 * 3600, versions, meter_scale)


@pytest.mark.parametrize("cause", CAUSES)
def test_every_cause_is_recognized(cause, truth, measurements, healthy):
    version = explain(broken_rack(cause, truth, measurements), [healthy, healthy])

    assert version.reason.startswith(cause)
    assert version.reason.endswith("alarm at 36.20 h")
    assert version.knows_cause
    assert version.version == 3
    assert version.valid_from_s == pytest.approx(36.7 * 3600, abs=20)


@pytest.mark.parametrize("offset", [0.35, -0.35])
def test_small_error_of_the_thermometer_can_also_be_the_model(offset, measurements, healthy):
    broken = shift(measurements, "temp_return_meas", offset, FAULT_START_H)

    version = explain(broken, [healthy, healthy])

    assert version.reason.startswith(
        "cannot tell: thermometer is wrong or the model does not fit this load")
    assert not version.knows_cause
    assert not version.uses_thermometer


@pytest.mark.parametrize("cause", CAUSES)
def test_only_what_is_wrong_changes_in_the_model(cause, truth, measurements, healthy):
    version = explain(broken_rack(cause, truth, measurements), [healthy, healthy])

    has_new_flow = cause == "air flow changed"
    assert version.air_mass_flow == pytest.approx(1.4906 * (0.9 if has_new_flow else 1), rel=0.01)
    has_new_offset = cause == "inlet sensor is wrong"
    assert version.inlet_offset == pytest.approx(-1.0 if has_new_offset else 0.0, abs=0.15)
    assert version.uses_power_meter == (cause != "power meter is wrong")
    assert version.uses_thermometer == (cause != "thermometer is wrong")


@pytest.mark.parametrize("cause", ["power meter is wrong", "thermometer is wrong"])
def test_without_the_server_thermometer_nobody_can_tell(cause, truth, measurements, healthy):
    broken = silence(broken_rack(cause, truth, measurements), "temp_server_meas", 0, 48)

    version = explain(broken, [healthy, healthy])

    assert version.reason.startswith(
        "cannot tell: power meter is wrong or thermometer is wrong, alarm"
    )
    assert (version.knows_cause, version.uses_thermometer, version.uses_power_meter) == (
        False, False, True
    )


@pytest.mark.parametrize("cause", CAUSES)
@pytest.mark.parametrize("silent", ["air_mass_flow_meas", "temp_supply_meas"])
def test_one_silent_witness_does_not_matter(silent, cause, truth, measurements, healthy):
    broken = silence(broken_rack(cause, truth, measurements), silent, 30, 48)

    version = explain(broken, [healthy, healthy])

    assert version.reason.startswith((cause, "cannot tell"))
    assert cause in version.reason


@pytest.mark.parametrize(
    ("sensor", "offset", "name"),
    [("air_mass_flow_meas", -0.15, "flow meter"),
     ("temp_supply_meas", 1.0, "supply air sensor"),
     ("temp_server_meas", 3.0, "server thermometer")],
)
@pytest.mark.parametrize("cause", CAUSES)
def test_witness_that_was_wrong_before_the_alarm_is_ignored(
    sensor, offset, name, cause, truth, measurements, healthy
):
    broken = shift(broken_rack(cause, truth, measurements), sensor, offset, start_h=30)

    version = explain(broken, [healthy, healthy])

    assert version.reason.endswith(f"alarm at 36.20 h, {name} ignored")
    assert cause in version.reason


@pytest.mark.parametrize(
    ("sensor", "offset"),
    [("air_mass_flow_meas", 0.03), ("temp_supply_meas", 0.3), ("temp_server_meas", 0.6)],
)
@pytest.mark.parametrize("cause", CAUSES)
def test_witness_with_a_small_error_is_still_asked(
    sensor, offset, cause, truth, measurements, healthy
):
    slightly_wrong = shift(broken_rack(cause, truth, measurements), sensor, offset, start_h=30)

    version = explain(slightly_wrong, [healthy, healthy])

    assert version.reason.endswith("alarm at 36.20 h")
    assert cause in version.reason


def test_constant_error_of_the_flow_meter_is_known_from_day_1(truth, measurements, healthy):
    broken = broken_rack("air flow changed", truth, measurements)
    broken["air_mass_flow_meas"] *= 1.1

    version = explain(broken, [healthy, healthy], meter_scale=1 / 1.1)

    assert version.reason == "air flow changed, -10% since day 1, alarm at 36.20 h"


def test_large_fault_does_not_make_good_witnesses_suspicious(truth, healthy):
    # Something blocks the rack: the alarm comes when the witnesses have seen it for 12 min
    is_before = truth["time_s"] < FAULT_START_H * 3600
    blocked = rerun_model(
        truth.assign(air_mass_flow=truth["air_mass_flow"].where(is_before, 0.2 * 1.4906))
    )

    version = explain(add_sensor_faults(blocked), [healthy, healthy])

    assert version.reason == "air flow changed, -80% since day 1, alarm at 36.20 h"


def test_witness_that_breaks_together_with_the_rack_can_only_cause_doubts(
    truth, measurements, healthy
):
    # The flow meter shows a clogged filter, but the server thermometer does not see it
    broken = shift(measurements, "temp_return_meas", 1.0, FAULT_START_H)
    broken = shift(broken, "air_mass_flow_meas", -0.13, FAULT_START_H)

    version = explain(broken, [healthy, healthy])

    assert not version.knows_cause
    assert "thermometer is wrong" in version.reason


def test_frozen_thermometer_needs_no_witnesses(measurements, healthy):
    version = explain(freeze(measurements, "temp_return_meas", FAULT_START_H), [healthy, healthy])

    assert version.reason.startswith("thermometer is frozen")
    assert (version.uses_thermometer, version.knows_cause) == (False, True)


def test_total_change_of_the_flow_is_counted_from_day_1(truth, measurements, healthy):
    # The filter has already lost 5 % and gets worse, together it is 10 %
    old = replace(healthy, version=3, air_mass_flow=0.95 * 1.4906, valid_from_s=36.0 * 3600)

    version = explain(broken_rack("air flow changed", truth, measurements),
                      [healthy, healthy, old])

    assert version.reason.startswith("air flow changed, -10% since day 1")


def test_total_correction_of_the_inlet_sensor_is_counted_from_day_1(measurements, healthy):
    old = replace(healthy, version=3, inlet_offset=-0.6, valid_from_s=36.0 * 3600)

    version = explain(shift(measurements, "temp_inlet_meas", 1.0, FAULT_START_H),
                      [healthy, healthy, old])

    assert version.inlet_offset == pytest.approx(-1.0, abs=0.15)
    assert f"corrected by {version.inlet_offset:+.1f} degC since day 1" in version.reason


@pytest.mark.parametrize("is_ignored", [False, True])
def test_server_is_calibrated_again_with_the_new_air_flow(
    is_ignored, truth, measurements, healthy
):
    broken = broken_rack("air flow changed", truth, measurements)
    if is_ignored:
        broken = shift(broken, "temp_server_meas", 3.0, start_h=30)

    version = explain(broken, [healthy, healthy])

    # The exponent is wrong by 0.2, the new resistance makes up for it
    expected = healthy.server_resistance * (1 if is_ignored else 0.9**0.2)
    assert version.server_resistance == pytest.approx(expected, rel=0.007)


def test_without_the_power_meter_the_server_thermometer_is_the_suspect(measurements, healthy):
    rack = measurements.assign(
        power_meter=np.nan, temp_inlet_calc=measurements["temp_supply_meas"]
    )
    rack = shift(rack, "temp_return_meas", 1.0, FAULT_START_H)
    window = rack[rack["time_s"].between(36.2 * 3600, 36.7 * 3600)]

    version = explain_alarm(rack, window, 36.2 * 3600, [healthy, healthy], meter_scale=1.0)

    assert version.reason.startswith(
        "cannot tell: server thermometer is wrong or thermometer is wrong"
    )
