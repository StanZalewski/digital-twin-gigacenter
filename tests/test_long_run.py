from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data.generate import HEAT_NOISE_REL
from estimation.model_version import ModelVersion
from scripts.long_run import CLOGGING, FLOW_LOSS, SENSOR_FAULTS, daily_errors, make_long_run


@pytest.fixture(scope="module")
def long_run():
    return make_long_run()


def test_air_flow_falls_and_comes_back(long_run):
    truth, _ = long_run
    flow = truth["air_mass_flow"] / truth["air_mass_flow"].iloc[0]
    hours = truth["time_s"] / 3600
    _, start_h, end_h = CLOGGING

    assert (flow[hours <= start_h] == 1).all()
    assert flow[hours < end_h].iloc[-1] == pytest.approx(1 - FLOW_LOSS, abs=1e-4)
    assert (flow[hours >= end_h] == 1).all()


def test_every_sensor_is_broken_only_when_planned(long_run):
    truth, measurements = long_run
    hours = truth["time_s"] / 3600
    (_, wrong_h, repaired_h), (_, power_h, replaced_h), (_, silent_h, back_h) = SENSOR_FAULTS
    error = measurements["temp_return_meas"] - truth["temp_sensor"]
    extra_heat = measurements["it_heat_meas"] - truth["it_heat"]

    assert error[hours.between(wrong_h, repaired_h)].mean() == pytest.approx(1.0, abs=0.02)
    assert error[hours.between(24, wrong_h)].mean() == pytest.approx(0.0, abs=0.02)
    assert extra_heat[hours.between(power_h, replaced_h)].mean() == pytest.approx(1500, rel=0.02)
    assert abs(extra_heat[hours < power_h].mean()) < 15_000 * HEAT_NOISE_REL / 50
    assert measurements["temp_return_meas"][hours.between(silent_h, back_h)].isna().all()


def test_daily_errors_are_counted_per_day():
    time_s = np.arange(0, 2 * 86_400, 43_200)
    truth = pd.DataFrame({"time_s": time_s, "temp_return": 30.0})
    measurements = pd.DataFrame({"temp_return_meas": [31.0, 31.0, 30.0, 34.0]})
    state = pd.DataFrame({"temp_return_est": [30.0, 30.0, 30.0, 32.0],
                          "temp_return_std": [0.5, 0.5, 0.5, 0.5]})
    first = ModelVersion(1, 1, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                         True, True, False, True, "start")
    new = replace(first, version=3, valid_from_s=90_000.0, reason="air flow changed")
    versions = [first, first, new]

    days = daily_errors(truth, measurements, versions, state)

    assert days["thermometer"].tolist() == pytest.approx([1.0, 8**0.5])
    assert days["twin"].tolist() == pytest.approx([0.0, 2**0.5])
    assert days["covered"].tolist() == [1.0, 0.5]
    assert days["new_versions"].tolist() == [0, 1]
