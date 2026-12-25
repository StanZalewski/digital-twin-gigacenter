import pytest

from data.generate import FAILURE_END_S, FAILURE_START_S, server_temperature

# Values from the table "Sensor assumptions" in docs/data_contract.md
RELATIVE_NOISE = {"it_heat": 0.03, "air_mass_flow": 0.05, "cooling_power": 0.02, "fan_speed": 0.01}
ABSOLUTE_NOISE = {"temp_return": 0.5, "temp_supply": 0.2, "temp_inlet": 0.2, "temp_server": 0.5}


@pytest.mark.parametrize(("signal", "noise"), RELATIVE_NOISE.items())
def test_relative_noise_matches_the_contract(truth, measurements, signal, noise):
    error = measurements[f"{signal}_meas"] / truth[signal] - 1

    assert error.std() == pytest.approx(noise, rel=0.05)
    assert error.mean() == pytest.approx(0, abs=0.05 * noise)


@pytest.mark.parametrize(("signal", "noise"), ABSOLUTE_NOISE.items())
def test_absolute_noise_matches_the_contract(truth, measurements, signal, noise):
    all_signals = truth.assign(temp_server=server_temperature(truth))

    error = measurements[f"{signal}_meas"] - all_signals[signal]

    assert error.std() == pytest.approx(noise, rel=0.05)
    assert error.mean() == pytest.approx(0, abs=0.05 * noise)


def test_gaps_match_the_contract(truth, measurements):
    is_failure = (truth["time_s"] >= FAILURE_START_S) & (truth["time_s"] < FAILURE_END_S)
    is_missing = measurements["temp_return_meas"].isna()

    assert is_missing[is_failure].all()
    assert is_missing[~is_failure].mean() == pytest.approx(0.05, abs=0.01)
    assert (measurements["sensor_ok"] == 0).equals(is_missing)
