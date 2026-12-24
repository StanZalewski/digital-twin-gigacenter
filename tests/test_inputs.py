import numpy as np
import pandas as pd
import pytest

from estimation.inputs import drop_frozen, error_variance, hold_last_reading, prepare_inputs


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


def test_frozen_meter_gives_no_new_readings():
    kept = drop_frozen(pd.Series([1.0, 2.0, 2.0, np.nan, 2.0, 3.0]))

    assert kept.dropna().index.tolist() == [0, 1, 5]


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
