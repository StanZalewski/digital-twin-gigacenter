import pandas as pd
import pytest

from scripts.evaluate import CLOGGED
from scripts.two_faults import SECOND_AFTER_H, break_two, judge_two, list_jobs, summarize_two

THERMOMETER, POWER_METER = "thermometer", "power meter"


@pytest.mark.parametrize(("reasons", "answer"), [
    ([], "no alarm"),
    (["cannot tell: power meter is wrong or thermometer is wrong"], "cannot tell"),
    (["thermometer is wrong, not used any more"], "one cause"),
    (["cannot tell: ...", "power meter is wrong", "thermometer fits again"], "one cause"),
    (["power meter is wrong", "thermometer is wrong"], "both causes"),
    (["power meter is wrong", "air flow changed, -5%"], "wrong cause"),
])
def test_answer_is_compared_with_both_causes(reasons, answer):
    assert judge_two(THERMOMETER, POWER_METER, reasons) == answer


@pytest.mark.parametrize(("first", "second"), [(CLOGGED, THERMOMETER), (THERMOMETER, CLOGGED)])
def test_faults_start_in_the_given_order(first, second):
    truth, broken, first_h, second_h = break_two(first, second, 1, SECOND_AFTER_H, seed=1)

    lost_air = truth["air_mass_flow"] < 0.95 * truth["air_mass_flow"].iloc[0]
    clogged_h = truth.loc[lost_air, "time_s"].iloc[0] / 3600
    hours = truth["time_s"] / 3600
    error = broken["temp_return_meas"] - truth["temp_sensor"]
    sensor_h = second_h if second == THERMOMETER else first_h
    assert second_h - first_h == pytest.approx(SECOND_AFTER_H)
    assert clogged_h == pytest.approx(first_h if first == CLOGGED else second_h, abs=0.01)
    assert error[hours.between(sensor_h - 2, sensor_h - 0.01)].mean() == pytest.approx(0, abs=0.1)
    assert error[hours.between(sensor_h, sensor_h + 2)].mean() == pytest.approx(1, abs=0.1)


def test_every_pair_is_tried_at_once_and_in_both_orders():
    pairs = {(first, second, gap_h) for first, second, _, gap_h, _ in list_jobs(1)}

    assert len(pairs) == 6 + 12
    assert len(list_jobs(1)) == 2 * 6 + 2 * 9 + 3  # air can only get less


def test_summary_counts_the_answers():
    run = {"gap_h": 0.0, "first": "a", "second": "b", "second_sign": 1, "covered": 0.5}
    runs = pd.DataFrame([{**run, "rmse": 1.0, "answer": "no alarm"},
                         {**run, "rmse": 2.0, "answer": "one cause"}])

    row = summarize_two(runs).iloc[0]

    assert (row["rmse"], row["no alarm"], row["one cause"]) == (1.5, 1, 1)
    assert row["wrong cause"] == 0  # also an answer that never came has its column
