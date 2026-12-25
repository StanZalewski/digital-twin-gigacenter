import pandas as pd
import pytest

from data.mismatch import Mismatch
from scripts.evaluate import (
    CLOGGED,
    WOBBLING,
    count_answers,
    judge,
    make_run,
    summarize,
)


@pytest.mark.parametrize(
    ("scenario", "reasons", "expected"),
    [
        ("healthy", [], "no alarm"),
        ("healthy", ["cannot tell: a or b, alarm at 50 h"], "cannot tell"),
        ("healthy", ["air flow changed, -3% since day 1"], "wrong cause"),
        (CLOGGED, ["air flow changed, -10% since day 1"], "right cause"),
        (CLOGGED, ["cannot tell: a or b", "air flow changed, -10% since day 1"], "right cause"),
        (CLOGGED, ["thermometer is wrong, not used any more"], "wrong cause"),
        ("thermometer +1 degC", ["thermometer is wrong, not used any more"], "right cause"),
        ("thermometer +1 degC, 20 min", ["cannot tell: a", "thermometer fits again"], "cannot tell"),
    ],
)
def test_answer_of_the_twin_is_judged(scenario, reasons, expected):
    assert judge(scenario, reasons) == expected


@pytest.mark.parametrize("scenario", [CLOGGED, WOBBLING])
def test_fault_of_the_rack_starts_at_the_random_hour(scenario):
    healthy, _, start_h = make_run("healthy", Mismatch(), seed=5)
    broken, _, same_start_h = make_run(scenario, Mismatch(), seed=5)

    is_before = healthy["time_s"] < start_h * 3600
    difference = (broken["temp_return"] - healthy["temp_return"]).abs()
    assert start_h == same_start_h
    assert difference[is_before].max() == 0
    assert difference[~is_before].max() > 0.3


def test_every_seed_gives_another_rack():
    first, first_meas, _ = make_run("healthy", Mismatch(), seed=5)
    second, second_meas, _ = make_run("healthy", Mismatch(), seed=6)

    assert first["air_mass_flow"][0] != second["air_mass_flow"][0]
    assert first_meas["temp_inlet_meas"][0] != second_meas["temp_inlet_meas"][0]


def test_interval_matches_hand_calculation():
    # Mean 2, standard deviation 1, t = 4.303 for 3 values: 4.303 / sqrt(3) = 2.484
    results = pd.DataFrame({"generator": "g", "scenario": "s", "block": "b", "method": "m",
                            "rmse": [1.0, 2.0, 3.0], "covered": 0.9})

    row = summarize(results).iloc[0]

    assert row["rmse"] == pytest.approx(2)
    assert row["ci95"] == pytest.approx(2.484, abs=0.001)
    assert row["n_seeds"] == 3


def test_answer_that_never_came_is_counted_as_0():
    run = {"generator": "g", "scenario": "s", "answer": "no alarm", "alarm_before_fault": True}

    row = count_answers(pd.DataFrame([run, run])).loc[("g", "s")]

    assert row.to_dict() == {"no alarm": 2, "right cause": 0, "cannot tell": 0, "wrong cause": 0,
                             "alarm before the fault": 2}
