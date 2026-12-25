import numpy as np
import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW
from data.racks import coupling_matrix, simulate_racks
from scripts.one_rack_check import AIR_MASS_FLOW


def test_one_rack_gives_the_same_truth_as_before(truth):
    one_rack = simulate_racks(np.zeros((1, 1)))

    assert one_rack[truth.columns].to_numpy(float) == pytest.approx(truth.to_numpy(float))


def test_two_racks_match_hand_calculation():
    # Both racks have 15 kW at 18 h: rise = 10 + 0.05 * rise, so rise = 10 / 0.95 = 10.53 degC
    truth = simulate_racks(coupling_matrix(2, 0.05))
    rows = truth[truth["time_s"] == 18 * 3600]

    assert rows["it_heat"].tolist() == [15_000, 15_000]
    assert rows["temp_return"].tolist() == pytest.approx([32.53, 32.53], abs=0.01)
    assert rows["temp_inlet"].tolist() == pytest.approx([22.53, 22.53], abs=0.01)


def test_heat_goes_from_the_column_rack_to_the_row_rack():
    # Only rack 2 warms rack 1: 10 % of its rise of 10 degC
    truth = simulate_racks(np.array([[0.0, 0.1], [0.0, 0.0]]))
    rows = truth[truth["time_s"] == 18 * 3600]

    assert rows["temp_inlet"].tolist() == pytest.approx([23.0, 22.0], abs=0.01)


def test_coupling_matrix_joins_only_neighbours():
    expected = [[0, 0.1, 0], [0.1, 0, 0.1], [0, 0.1, 0]]

    assert coupling_matrix(3, 0.1) == pytest.approx(np.array(expected))


def test_only_the_clogged_rack_loses_air():
    truth = simulate_racks(coupling_matrix(3), clogged_rack=2)
    flow = truth.pivot(index="time_s", columns="rack_id", values="air_mass_flow")

    assert (flow[[1, 3]] == AIR_MASS_FLOW).all().all()
    assert (flow.loc[DRIFT_START_S:, 2] == DRIFTED_FLOW).all()
    assert (flow.loc[: DRIFT_START_S - 10, 2] == AIR_MASS_FLOW).all()


def test_racks_share_the_supply_sensor_but_not_the_inlet_sensor(racks_measurements):
    supply = racks_measurements.pivot(index="time_s", columns="rack_id", values="temp_supply_meas")
    inlet = racks_measurements.pivot(index="time_s", columns="rack_id", values="temp_inlet_meas")

    assert (supply[1] == supply[2]).all()
    assert (inlet[1] != inlet[2]).all()
