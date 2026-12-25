import numpy as np
import pandas as pd
import pytest

from data.generate import FAN_SPEED, add_sensor_faults
from estimation.inputs import (
    MAX_READING_AGE,
    drop_false_stops,
    drop_frozen,
    error_variance,
    fan_often_repeats,
    hold_last_reading,
    prepare_inputs,
)


def test_gap_is_filled_and_age_counts_the_steps():
    values, age = hold_last_reading(pd.Series([5.0, np.nan, np.nan, 7.0]))

    assert values.tolist() == [5, 5, 5, 7]
    assert age.tolist() == [0, 1, 2, 0]


def test_rows_before_the_first_reading_are_older_than_everything():
    values, age = hold_last_reading(pd.Series([np.nan, 6.0, 7.0]))

    assert values.tolist() == [6, 6, 7]
    assert age.tolist() == [3, 0, 0]


def test_sensor_without_readings_is_rejected():
    with pytest.raises(ValueError, match="no readings"):
        hold_last_reading(pd.Series([np.nan, np.nan], name="it_heat_meas"))


@pytest.mark.parametrize("period", [1, 3], ids=["reading every 10 s", "reading every 30 s"])
def test_frozen_sensor_gives_no_new_readings_after_5_min(period):
    values = pd.Series([1.0] + 60 * [2.0] + [3.0])
    values = values.where((values.index - 1) % period == 0)  # row 1 is the first repeated value

    kept = drop_frozen(values).dropna().index

    assert kept[kept < 61].max() == 31  # 30 steps after row 1
    assert 61 in kept  # a new value, the sensor works again


def test_short_repetition_is_not_a_failure():
    # A sensor with a coarse resolution shows the same value for 4 min
    values = pd.Series(24 * [21.5] + 24 * [22.0])

    pd.testing.assert_series_equal(drop_frozen(values), values)


def test_repeated_error_adds_up_to_n_squared():
    # 5 steps with the same error of 2 W: (5 * 2)^2 = 100 W^2, independent errors: 5 * 4 = 20
    variance = error_variance(np.arange(5), noise=2.0, old_error=50.0)

    assert variance.sum() == pytest.approx(100)


def test_silent_sensor_is_trusted_much_less():
    fresh, silent = error_variance(np.array([0, 30]), noise=0.03, old_error=0.5)

    assert np.sqrt(silent / fresh) > 10


@pytest.mark.parametrize("fault", ["missing row", "two racks"])
def test_table_that_is_not_one_row_per_step_is_rejected(fault, measurements):
    if fault == "missing row":
        table = measurements.drop(index=100)
    else:
        table = pd.concat([measurements, measurements.assign(rack_id=2)]).sort_values("time_s")

    with pytest.raises(ValueError, match="one rack"):
        prepare_inputs(table, air_mass_flow=1.5)


@pytest.mark.parametrize(
    ("metered_flow", "is_stop"), [(1.5, False), (0.0, True), (np.nan, True)],
    ids=["air still moves", "no air", "silent flow meter"],
)
def test_stop_of_the_fans_needs_a_flow_meter_that_agrees(metered_flow, is_stop):
    table = pd.DataFrame({"fan_speed_meas": [0.8, 0.0], "air_mass_flow_meas": [1.5, metered_flow]})
    if np.isnan(metered_flow):
        table["air_mass_flow_meas"] = np.nan

    fan_speed = drop_false_stops(table)

    assert fan_speed[0] == 0.8
    assert (fan_speed[1] == 0) == is_stop


def test_fan_with_a_fixed_speed_is_not_a_frozen_sensor(measurements):
    fixed = measurements.assign(fan_speed_meas=FAN_SPEED)

    assert fan_often_repeats(fixed)
    assert prepare_inputs(fixed.assign(fan_can_repeat=True), 1.5).age.max() <= MAX_READING_AGE
    assert prepare_inputs(fixed, 1.5).age.max() > MAX_READING_AGE


def test_noisy_fan_sensor_does_not_repeat_its_value(measurements):
    assert not fan_often_repeats(measurements)


def test_fan_sensor_that_is_frozen_on_day_1_is_not_trusted(controlled_truth):
    # The controller changes the fan speed, so the flow meter moves and the sensor does not
    stuck = add_sensor_faults(controlled_truth).assign(fan_speed_meas=FAN_SPEED)

    assert not fan_often_repeats(stuck)
