import numpy as np
import pytest

from data.mismatch import (
    ALL_EFFECTS,
    HIDDEN_HEAT,
    SECOND_MASS,
    SLOW_SENSOR,
    Mismatch,
    rerun_real_rack,
)
from model.steady_state import C_A

HOUR = 360          # rows
LOAD_STEP = 8 * HOUR  # row, the load jumps from 6 to 15 kW


def test_without_effects_the_rack_is_model_a(truth):
    real = rerun_real_rack(truth, Mismatch())

    # Steps of 2 s and not 10 s, so a small difference during a load step is right
    assert (real["temp_return"] - truth["temp_return"]).abs().max() < 0.3
    assert real["temp_return"][LOAD_STEP - 1] == pytest.approx(26, abs=0.001)


@pytest.mark.parametrize("effect", [SECOND_MASS, SLOW_SENSOR], ids=["second mass", "slow sensor"])
def test_slow_effects_do_not_change_the_steady_temperature(effect, truth):
    real = rerun_real_rack(truth, effect)

    # Day: 15 000 W / (1.4906 * 1006.3) = 10 degC above the inlet air
    assert real["temp_sensor"][19 * HOUR] == pytest.approx(32, abs=0.01)


def test_second_mass_makes_the_rack_faster_first_and_slower_later(truth):
    simple = rerun_real_rack(truth, Mismatch())["temp_return"]
    real = rerun_real_rack(truth, SECOND_MASS)["temp_return"]

    assert real[LOAD_STEP + 3] > simple[LOAD_STEP + 3]
    assert real[LOAD_STEP + 90] < simple[LOAD_STEP + 90]


def test_slow_thermometer_is_late_by_its_time_constant(truth):
    ramp = truth.assign(it_heat=6_000 + truth["time_s"] / 10)  # after a while a steady ramp

    real = rerun_real_rack(ramp, SLOW_SENSOR)

    rate = (1 / 10) / (1.4906 * C_A)  # degC/s
    lag = real["temp_return"] - real["temp_sensor"]
    assert lag[HOUR:].mean() == pytest.approx(60 * rate, rel=0.02)


def test_hidden_heat_warms_the_rack_and_no_meter_sees_it(truth):
    real = rerun_real_rack(truth, HIDDEN_HEAT)

    # 600 W / (1.4906 * 1006.3) = 0.4 degC at 15 h
    assert (real["temp_return"] - truth["temp_return"])[15 * HOUR] == pytest.approx(0.4, abs=0.01)
    assert real["it_heat"].equals(truth["it_heat"])


def test_all_effects_together_stay_finite(truth):
    real = rerun_real_rack(truth, ALL_EFFECTS)

    assert np.isfinite(real[["temp_return", "temp_sensor"]]).all().all()
    assert real["temp_return"].between(25, 34).all()
