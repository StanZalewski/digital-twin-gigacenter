import numpy as np
import pandas as pd
import pytest

from data.faults import silence
from data.generate import add_sensor_faults
from data.racks import coupling_matrix, simulate_racks
from estimation.coupling import BLOCK_S, calculate_inlet, calibrate_coupling


@pytest.mark.parametrize(
    "matrix",
    [np.zeros((3, 3)), coupling_matrix(3, 0.12), np.array([[0.1, 0.0], [0.04, 0.0]])],
    ids=["no coupling", "strong neighbours", "own air comes back"],
)
def test_calibration_finds_the_true_shares(matrix):
    coupling = calibrate_coupling(add_sensor_faults(simulate_racks(matrix)))

    assert coupling.matrix == pytest.approx(matrix, abs=0.006)
    assert np.abs(coupling.matrix - matrix).max() < 4 * coupling.matrix_error.max()


def test_constant_difference_between_sensors_is_not_taken_for_heat(racks_measurements):
    is_rack_2 = racks_measurements["rack_id"] == 2
    shifted = racks_measurements.assign(
        temp_inlet_meas=racks_measurements["temp_inlet_meas"] + 0.5 * is_rack_2
    )

    healthy, coupling = calibrate_coupling(racks_measurements), calibrate_coupling(shifted)

    assert coupling.matrix == pytest.approx(healthy.matrix)
    assert coupling.offset - healthy.offset == pytest.approx([0, 0.5, 0])


def test_racks_with_the_same_load_cannot_be_told_apart(racks_truth, racks_measurements):
    first = racks_truth[racks_truth["rack_id"] == 1]
    same_load = pd.concat([first, first.assign(rack_id=2)]).sort_values(["time_s", "rack_id"])

    same = calibrate_coupling(add_sensor_faults(same_load))
    different = calibrate_coupling(racks_measurements)

    assert same.matrix_error.max() > 10 * different.matrix_error.max()


def test_slow_disturbance_makes_the_shares_less_certain(racks_measurements):
    # The inlet air drifts by 0.3 degC up and down for reasons that nobody measures
    slow_wave = 0.3 * np.sin(2 * np.pi * racks_measurements["time_s"] / (5 * 3600))
    disturbed = racks_measurements.assign(
        temp_inlet_meas=racks_measurements["temp_inlet_meas"] + slow_wave
    )

    coupling = calibrate_coupling(disturbed)

    error = coupling.matrix - coupling_matrix(3)
    assert np.sqrt((error**2).mean()) < 1.5 * coupling.matrix_error.mean()


def test_calculated_inlet_air_is_close_to_the_true_one(racks_truth, racks_measurements):
    coupling = calibrate_coupling(racks_measurements)

    error = calculate_inlet(racks_measurements, coupling) - racks_truth["temp_inlet"]

    assert error.groupby(racks_truth["rack_id"]).mean().abs().max() < 0.02
    assert error.std() < 0.22  # the noise of the supply air sensor stays


def test_calculated_inlet_repeats_the_constant_error_of_the_inlet_sensor(racks_measurements):
    is_rack_2 = racks_measurements["rack_id"] == 2
    shifted = racks_measurements.assign(
        temp_inlet_meas=racks_measurements["temp_inlet_meas"] + 0.5 * is_rack_2
    )

    inlet = calculate_inlet(shifted, calibrate_coupling(shifted))
    healthy = calculate_inlet(racks_measurements, calibrate_coupling(racks_measurements))

    assert (inlet - healthy).to_numpy() == pytest.approx(0.5 * is_rack_2.to_numpy())


def test_calculated_inlet_does_not_use_the_inlet_sensor(racks_measurements):
    coupling = calibrate_coupling(racks_measurements)
    broken = racks_measurements.assign(temp_inlet_meas=np.nan)

    pd.testing.assert_series_equal(
        calculate_inlet(broken, coupling), calculate_inlet(racks_measurements, coupling)
    )


def test_calculated_inlet_ignores_a_wild_reading_of_a_neighbour(racks_measurements):
    coupling = calibrate_coupling(racks_measurements)
    wild = racks_measurements.copy()
    wild.loc[wild.index[30_001], "temp_return_meas"] = 85.0  # rack 2

    difference = calculate_inlet(wild, coupling) - calculate_inlet(racks_measurements, coupling)

    assert racks_measurements["rack_id"].iloc[30_001] == 2
    assert difference.abs().max() < 0.1


def test_calculated_inlet_has_gaps_where_the_supply_sensor_is_silent(racks_measurements):
    coupling = calibrate_coupling(racks_measurements)
    is_silent = racks_measurements["time_s"].between(30 * 3600, 31 * 3600)

    inlet = calculate_inlet(silence(racks_measurements, "temp_supply_meas", 30, 31), coupling)

    assert inlet.isna().equals(is_silent)


def test_too_little_data_is_rejected(racks_measurements):
    is_short = racks_measurements["time_s"] < 3 * BLOCK_S

    with pytest.raises(ValueError, match="complete blocks"):
        calibrate_coupling(racks_measurements[is_short])
