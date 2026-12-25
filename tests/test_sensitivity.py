import numpy as np
import pandas as pd
import pytest

from data.generate import server_temperature
from data.mismatch import Mismatch
from scripts.evaluate import HEALTHY, make_run
from scripts.sensitivity import (
    SENSORS,
    change,
    keep_rows,
    run_clogged,
    scale_noise,
    summarize_clogged,
)


@pytest.fixture(scope="module")
def rack():
    truth, measurements, _ = make_run(HEALTHY, Mismatch(), seed=1)
    return truth.assign(temp_server=server_temperature(truth)), measurements


def test_only_the_chosen_sensor_gets_more_noise(rack):
    truth, measurements = rack
    noisy = scale_noise(measurements, truth, 3.0, ["temp_return_meas"])

    error = noisy["temp_return_meas"] - truth["temp_return"]
    assert error.std() == pytest.approx(1.5, rel=0.03)  # 0.5 degC in the data contract
    assert (noisy["it_heat_meas"] == measurements["it_heat_meas"]).all()


def test_no_noise_gives_the_true_values(rack):
    truth, measurements = rack
    exact = change("noise of all sensors", 0.0, measurements, truth, seed=1)

    for reading, true_value in SENSORS.items():
        is_there = exact[reading].notna()
        assert np.allclose(exact[reading][is_there], truth[true_value][is_there])


def test_readings_come_once_per_period(rack):
    truth, measurements = rack
    rare = change("time between readings", 60, measurements, truth, seed=1)

    assert (rare.loc[rare["it_heat_meas"].notna(), "time_s"] % 60 == 0).all()
    assert rare["it_heat_meas"].notna().sum() == len(rare) / 6


def test_lost_rows_lose_all_sensors(rack):
    _, measurements = rack
    is_kept = np.arange(len(measurements)) % 2 == 0
    kept = keep_rows(measurements, is_kept)

    assert kept.loc[~is_kept, list(SENSORS)].isna().all().all()
    assert kept.loc[is_kept, "it_heat_meas"].equals(measurements.loc[is_kept, "it_heat_meas"])


def test_clogged_filter_is_named_with_a_slow_thermometer():
    runs = pd.DataFrame([run_clogged((30, 7100)), run_clogged((30, 7101))])

    row = summarize_clogged(runs).iloc[0]

    assert (row["racks"], row["named"], row["wrong_cause"]) == (2, 2, 0)
    assert 1 < row["median_delay_h"] < 4
